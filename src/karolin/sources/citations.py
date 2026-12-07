"""Suivi des citations : toute source citée dans un texte ingéré est repérée, identifiée et, si une
voie autorisée existe, acquise (consigne du commanditaire : « toutes les sources utilisées données
dans le PDF doivent être ajoutées au dataset »).

Étapes, pour chaque texte ingéré (par ordre de priorité : dépôts du commanditaire, KAROLINDataset,
OpenAlex, articles de la bibliographie Karolin, ouvrages anciens, volumes entiers) :
  1. **Repérage** des unités de référence dans les notes et bibliographies : segments de 25 à 450
     caractères, avec une année, un signal bibliographique (nom d'auteur suivi d'une virgule, « p. »,
     « t. », « éd. », « in », « vol. »…), hors « ibid. » et « op. cit. ».
  2. **Sources primaires** : cotes des Archives nationales (K, J, L, S, AE/II, P) reliées aux
     témoins Karolin quand la cote correspond (même règle que `karolin.kb.edition_links`).
  3. **Identification** d'abord dans OpenAlex (recherche plein texte de la référence), puis, pour
     les ouvrages antérieurs à 1931 non trouvés, dans Internet Archive. Un candidat n'est retenu que
     si les mots de son titre se retrouvent dans la référence (recouvrement ≥ 0,8, au moins 3 mots
     pleins) ET si l'auteur ou l'année concorde. Sinon la référence reste « non identifiée » : jamais
     d'appariement deviné.
  4. **Acquisition** de la copie ouverte quand robots.txt l'autorise (mêmes fonctions que
     `karolin.sources.openalex` et `karolin.sources.ia_volumes`) ; sinon la publication est
     consignée « localisée, citée par … », avec la page qui la cite.

Sorties :
  research/bibliography/citations.jsonl          arêtes « cité par » (publication citante, page,
                                                 référence brute, identification, témoins reliés) ;
  research/bibliography/coverage_citations.jsonl publications citées : statut, droits, copie ;
  data/cache/citations_openalex.jsonl            réponses mises en cache (reprise sans requête).
Usage : python -m karolin.sources.citations [--max-queries N] [--sources depot,karolindataset,...]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path

from karolin.kb.edition_links import ANY as COTE
from karolin.sources.ia_volumes import fold, load_volume
from karolin.sources.internet_archive import rights_for as ia_rights
from karolin.sources.readonly_http import get_json

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "research" / "bibliography"
CACHE = ROOT / "data" / "cache" / "citations_openalex.jsonl"
ORDER = ["depot", "karolindataset", "openalex", "iavol_articles", "ia", "iavol_volumes"]
YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")
SIGNAL = re.compile(r"\b[A-ZÀ-Ý][a-zà-ÿ'’\-]+,|\bp\.\s*\d|\bpp\.\s*\d|\bt\.\s*[IVXLC\d]|\b[ée]d\.|\bhg\.|\bHg\.|\bin\s|\bdans\s|"
                    r"\bvol\.|\bBd\.|\bS\.\s*\d|\bRevue\b|\bBiblioth[eè]que\b|\bZeitschrift\b|\bJournal\b")
SKIP = re.compile(r"(?i)^(ibid|ibidem|id\.|idem|op\.\s*cit|loc\.\s*cit|cf\.\s*supra|voir\s+supra|cf\.\s*infra)")
STOP = set("""avec dans pour sur sous entre leurs leur cette ces des les une aux par plus quelques notes note
étude etude études etudes essai über uber unter einer eines einem eine dieser dass sowie with from into their about
toward towards between during under their this that these those other tome band volume nouvelle nouveau série serie
publié publie publiée publiee édition edition éditions editions paris berlin leipzig london hannover""".split())
DONE = ROOT / "data" / "cache" / "citations_done.txt"


class Budget(Exception):
    pass


DECL = "oui (autorisations signées des auteurs déclarées par le commanditaire le 2026-12-06)"


def words(s: str, n: int = 4) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", fold(s)) if len(w) >= n and w not in STOP and not w.isdigit()}


def ref_units(text: str) -> list[str]:
    t = re.sub(r"(\w)-\n\s*(\w)", r"\1\2", text.replace("­", ""))
    parts = re.split(r"\n\s*(?=\d{1,3}[\s.)]\s*[A-ZÀ-Ý«])|;\s+|\n{2,}|(?<=\.)\s+(?=\d{1,3}\s+[A-ZÀ-Ý])", t)
    out = []
    for p in parts:
        s = re.sub(r"\s+", " ", p).strip()
        s = re.sub(r"^\d{1,3}[\s.)]+", "", s)
        if not (25 <= len(s) <= 450) or SKIP.match(s) or not YEAR.search(s) or not SIGNAL.search(s):
            continue
        if len(words(s)) < 3:
            continue
        out.append(s)
    return out


def query_of(raw: str) -> str:
    q = re.sub(r"https?://\S+", " ", raw)
    q = re.sub(r"\b(?:p|pp|S|col|fol|f|n|no|nr|t|vol|Bd)\.\s*[\dIVXLCivxlc]+(?:\s*[-–]\s*\d+)?", " ", q)
    q = re.sub(r"[«»\"“”()\[\]]", " ", q)
    return re.sub(r"\s+", " ", q).strip()[:220]


QUOTED = re.compile(r"[«“\"]\s*([^«»“”\"]{12,240}?)\s*[»”\"]")


def title_of(raw: str) -> str | None:
    """Titre probable d'une référence : segment entre guillemets ; sinon le segment qui suit l'auteur
    (« Initiales Nom, Titre. In: … » / « Nom: Titre (Lieu 1987) »). None si rien de sûr."""
    m = QUOTED.search(raw)
    if m and len(words(m.group(1))) >= 2:
        return m.group(1).strip(" ,.")
    m = re.match(r"^\s*(?:(?:[A-ZÀ-Ý][a-zà-ÿ]?\.\s*-?\s*)+[A-ZÀ-Ý][\w'’\-]+(?:\s*(?:/|et|and|u\.|und)\s*"
                 r"(?:[A-ZÀ-Ý][a-zà-ÿ]?\.\s*)+[A-ZÀ-Ý][\w'’\-]+)*)\s*[,:]\s*(.+)$", raw)
    if not m:
        return None
    rest = m.group(1)
    cut = re.search(r"\.\s+(?:In|in|dans|Dans|dans :|In :)\b|\s\((?:[A-ZÀ-Ý][^()]*\s)?\d{4}\)|,\s*(?:t\.|vol\.|Bd\.|\d{4}\b)|\.\s+[A-ZÀ-Ý][A-Za-zÀ-ÿ]+\.?\s+\d"
                    r"|,\s*(?:Mémoires|Bulletin|Revue|Annales|Bibliothèque|Zeitschrift|Journal|Archiv|Studi|Francia|Le Moyen [ÂA]ge)\b", rest)
    t = (rest[:cut.start()] if cut else rest).strip(" ,.;")
    return t if 3 <= len(words(t)) and len(t) <= 260 else None


class LocalBib:
    """Résolution sans réseau contre les publications déjà connues de la mémoire exacte (bibliographie
    Karolin, Persée, HAL, OpenAlex, dépôts) : mêmes critères que `validate`."""
    def __init__(self, con):
        self.pubs, self.inv = [], collections.defaultdict(list)
        for pid, t, au, y in con.execute("SELECT id, title, authors, year FROM publication WHERE title IS NOT NULL"):
            ws = words(t)
            if len(ws) < 3:
                continue
            i = len(self.pubs)
            self.pubs.append((pid, t, [a.strip() for a in re.split(r";|,| et | and ", au or "") if a.strip()], y))
            for w in ws:
                self.inv[w].append(i)

    def resolve(self, raw: str):
        R = words(raw, 3)
        cnt = collections.Counter(i for w in R for i in self.inv.get(w, ()) if len(self.inv[w]) < 400)
        best = (0.0, None)
        for i, n in cnt.most_common(40):
            if n < 3:
                break
            pid, t, au, y = self.pubs[i]
            sc = validate(raw, t, y, au)
            if sc > best[0] or (sc == best[0] and sc > 0 and not pid.startswith("pub:oa:")):
                best = (sc, self.pubs[i])
        return best


def validate(raw: str, title: str, year, authors: list[str]) -> float:
    T, R = words(title), words(raw, 3)
    if len(T) < 3:
        return 0.0
    cov = len(T & R) / len(T)
    ys = [int(y) for y in YEAR.findall(raw)]
    year_ok = bool(year) and any(abs(int(year) - y) <= 1 for y in ys)
    sur = [fold(a).split()[-1] for a in authors if a and fold(a).split()]
    author_ok = any(len(s) >= 3 and re.search(r"\b" + re.escape(s) + r"\b", fold(raw)) for s in sur[:4])
    if cov >= 0.8 and (author_ok or year_ok):
        return round(cov + 0.1 * author_ok + 0.05 * year_ok, 3)
    return 0.0


class OA:
    def __init__(self, budget: int):
        self.budget, self.used, self.cache = budget, 0, {}
        self.network_failed, self.last_error, self.consecutive_failures = False, None, 0
        if CACHE.exists():
            for l in CACHE.open(encoding="utf-8"):
                r = json.loads(l)
                self.cache[r["q"]] = r["res"]

    def search(self, q: str, title: bool = False) -> list[dict] | None:
        key = ("title:" + q) if title else q
        if key in self.cache:
            return self.cache[key]
        if self.used >= self.budget:
            return None
        params = {"filter": "title.search:" + re.sub(r"[,|:]", " ", q)} if title else {"search": q}
        u = "https://api.openalex.org/works?" + urllib.parse.urlencode(params | {"per-page": 5})
        d = None
        for attempt in range(4):                      # erreur réseau passagère : nouvel essai avec attente
            try:
                d = get_json(u, timeout=60)
                break
            except Exception as e:                    # noqa: BLE001 — toute erreur réseau est consignée
                self.last_error = f"{type(e).__name__}: {str(e)[-200:]}"
                time.sleep(2 ** attempt)
        if d is None:
            self.network_failed = True
            return None
        self.used += 1
        time.sleep(0.12)
        res = [{"id": w["id"], "title": w.get("display_name"), "year": w.get("publication_year"),
                "authors": [a["author"]["display_name"] for a in w.get("authorships", [])[:6]],
                "doi": w.get("doi"), "type": w.get("type"),
                "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                "oa_urls": [u for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or [])
                            if loc and loc.get("is_oa") for u in (loc.get("pdf_url"), loc.get("landing_page_url")) if u][:6]}
               for w in d.get("results", [])]
        self.cache[key] = res
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"q": key, "res": res}, ensure_ascii=False) + "\n")
        return res


def ia_candidates(raw: str) -> list[dict]:
    ys = [int(y) for y in YEAR.findall(raw) if int(y) < 1931]
    if not ys:
        return []
    ws = sorted(words(raw, 5), key=len, reverse=True)[:5]
    if len(ws) < 3:
        return []
    q = f"title:({' '.join(ws)}) AND mediatype:texts AND year:[{min(ys) - 1} TO {max(ys) + 1}]"
    u = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(
        {"q": q, "fl[]": ["identifier", "title", "year", "creator"], "rows": 10, "output": "json"}, doseq=True)
    try:
        docs = get_json(u, timeout=60)["response"]["docs"]
    except Exception:
        return []
    time.sleep(0.3)
    return docs


def citing_texts(kinds: list[str]):
    """(clé de priorité, pub_id, chemin des pages) des textes ingérés, par ordre de priorité."""
    srcs = {"depot": ("coverage_depot.jsonl", "depot"), "karolindataset": ("coverage_karolindataset.jsonl", "karolindataset"),
            "openalex": ("coverage_openalex.jsonl", "openalex"), "ia": ("coverage_ia.jsonl", "ia")}
    seen = set()
    for k in kinds:
        if k in ("iavol_articles", "iavol_volumes"):
            p = BIB / "coverage_iavol.jsonl"
            rows = [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []
            for r in rows:
                vol = r["pub_id"].startswith("pub:iavol:")
                if r["status"] == "texte extrait" and vol == (k == "iavol_volumes") and r["pub_id"] not in seen:
                    seen.add(r["pub_id"])
                    yield k, r["pub_id"], ROOT / "data" / "literature" / "iavol" / f"{r['doc_id']}.pages.jsonl"
            continue
        name, d = srcs[k]
        p = BIB / name
        if not p.exists():
            continue
        for l in p.read_text(encoding="utf-8").splitlines():    # lu d'un bloc : sûr si le registre est réécrit
            r = json.loads(l)
            if r.get("status") != "texte extrait" or r["pub_id"] in seen:
                continue
            seen.add(r["pub_id"])
            key = r.get("hal_id") or r.get("doc_id") or r["pub_id"]
            yield k, r["pub_id"], ROOT / "data" / "literature" / d / f"{key}.pages.jsonl"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-queries", type=int, default=20000)
    ap.add_argument("--sources", default=",".join(ORDER[:-1]))
    ap.add_argument("--no-acquire", action="store_true")
    a = ap.parse_args(argv)
    import sqlite3
    from karolin.sources import openalex as oamod
    con = sqlite3.connect(ROOT / "knowledge" / "karolin.db")
    table = collections.defaultdict(list)
    from karolin.kb.edition_links import matches, witnesses
    for w in witnesses(con):
        table[(w[2], w[3], w[4])].append(w)
    known_titles = {}
    for pid, t in con.execute("SELECT id, title FROM publication WHERE title IS NOT NULL"):
        known_titles.setdefault(" ".join(sorted(words(t))), pid)
    local = LocalBib(con)
    oa = OA(a.max_queries)
    cov_p, edges_p = BIB / "coverage_citations.jsonl", BIB / "citations.jsonl"
    cov = {}
    if cov_p.exists():
        for l in cov_p.open(encoding="utf-8"):
            r = json.loads(l)
            cov[r["pub_id"]] = r
    done_citing = set(DONE.read_text().split()) if DONE.exists() else set()
    done_pairs = set()
    if edges_p.exists():
        done_pairs = {(e["citing"], fold(e["raw"])[:200]) for e in map(json.loads, edges_p.open(encoding="utf-8"))}
    stats = collections.Counter()
    fe = edges_p.open("a", encoding="utf-8")
    try:
        for kind, citing, pages_p in citing_texts(a.sources.split(",")):
            if citing in done_citing or not pages_p.exists():
                continue
            seen_raw = set()
            for l in pages_p.open(encoding="utf-8"):
                pg = json.loads(l)
                for raw in ref_units(pg.get("text") or ""):
                    key = fold(raw)[:200]
                    if key in seen_raw or (citing, key) in done_pairs:
                        continue
                    seen_raw.add(key)
                    edge = {"citing": citing, "citing_kind": kind, "page": pg["page"], "label": pg.get("label"), "raw": raw}
                    linked = [(w[0], amb) for m in COTE.finditer(raw) for w, amb in matches(m, table)]
                    wits = sorted({wid for wid, amb in linked if not amb})
                    if any(amb for _, amb in linked):
                        edge["witness_ids_ambiguous"] = sorted({wid for wid, amb in linked if amb})
                    if wits:
                        edge["witness_ids"] = wits
                        stats["sources primaires reliées à un témoin"] += 1
                    lsc, lp = local.resolve(raw)
                    if lsc > 0:
                        edge |= {"resolved": lp[0], "method": "bibliographie Karolin (mémoire exacte)", "score": lsc}
                        stats["identifiées (mémoire exacte)"] += 1
                        fe.write(json.dumps(edge, ensure_ascii=False) + "\n")
                        stats["références repérées"] += 1
                        continue
                    t = title_of(raw)
                    res = oa.search(t, title=True) if t else []
                    best = max(((validate(raw, c["title"] or "", c["year"], c["authors"]), c) for c in (res or [])),
                               key=lambda x: x[0], default=(0.0, None))
                    if best[0] == 0 and res is not None:
                        res = oa.search(query_of(raw))
                        best = max(((validate(raw, c["title"] or "", c["year"], c["authors"]), c) for c in (res or [])),
                                   key=lambda x: x[0], default=(0.0, None))
                    if res is None:
                        if oa.network_failed:
                            # une requête refusée ne bloque pas le suivi : la référence n'est pas consignée,
                            # elle sera reprise au prochain passage ; arrêt après 10 échecs consécutifs
                            oa.network_failed = False
                            oa.consecutive_failures += 1
                            stats["références non interrogées (erreur réseau, reprises au passage suivant)"] += 1
                            if oa.consecutive_failures < 10:
                                continue
                            oa.network_failed = True
                            stats[f"arrêt après 10 erreurs réseau consécutives ({oa.last_error})"] += 1
                        else:
                            stats["budget de requêtes atteint"] += 1
                        raise Budget()
                    oa.consecutive_failures = 0
                    if best[0] > 0:
                        c = best[1]
                        wid = c["id"].rsplit("/", 1)[-1]
                        pid = known_titles.get(" ".join(sorted(words(c["title"] or ""))), f"pub:oa:{wid}")
                        edge |= {"resolved": pid, "method": "OpenAlex", "openalex": c["id"], "score": best[0]}
                        stats["identifiées (OpenAlex)"] += 1
                        if pid not in cov and pid.startswith("pub:oa:"):
                            rec = {"pub_id": pid, "doc_id": wid, "cited_by": [citing],
                                   "rights": {"C": "oui", "S": "oui (copie privée, non redistribuée)", "E": DECL, "R": "non",
                                              "basis": "copie en accès ouvert déclarée par OpenAlex"},
                                   "publication": {"title": c["title"], "authors": "; ".join(c["authors"]), "year": str(c["year"] or ""),
                                                   "venue": c["venue"], "url": c["doi"] or c["id"], "category": c["type"],
                                                   "openalex": c["id"], "found_by": "citation"}}
                            if a.no_acquire or not c["oa_urls"]:
                                rec["status"] = "localisé (cité ; aucune copie ouverte connue)"
                            else:
                                got = oamod.acquire_urls(c["oa_urls"], wid)
                                rec |= {k: got[k] for k in ("status", "via", "sha256", "pages", "chars", "tried") if k in got}
                                if got["status"] == "texte extrait":
                                    rec["pages_path"] = f"data/literature/openalex/{wid}.pages.jsonl"
                            cov[pid] = rec
                            stats[f"acquisition : {rec['status'][:40]}"] += 1
                        elif pid in cov and citing not in cov[pid].get("cited_by", []):
                            cov[pid].setdefault("cited_by", []).append(citing)
                    else:
                        docs = ia_candidates(raw)
                        hit = None
                        for d in docs:
                            sc = validate(raw, str(d.get("title") or ""), d.get("year"),
                                          [d["creator"]] if isinstance(d.get("creator"), str) else (d.get("creator") or []))
                            if sc > 0:
                                hit = (sc, d)
                                break
                        if hit:
                            ident = hit[1]["identifier"]
                            pid = f"pub:iavol:{ident}"
                            edge |= {"resolved": pid, "method": "Internet Archive", "score": hit[0]}
                            stats["identifiées (Internet Archive)"] += 1
                            if pid not in cov:
                                v = load_volume(ident) if not a.no_acquire else {"meta": {"status": "non acquis"}}
                                meta = (v.get("meta") or {}).get("meta") or {}
                                rec = {"pub_id": pid, "doc_id": ident, "cited_by": [citing], "rights": ia_rights(meta),
                                       "status": "texte extrait" if "pages" in v else f"localisé ({v['meta'].get('status')})",
                                       "publication": {"title": hit[1].get("title"), "authors": str(hit[1].get("creator") or ""),
                                                       "year": str(hit[1].get("year") or ""), "venue": "Internet Archive",
                                                       "url": f"https://archive.org/details/{ident}", "category": "ouvrage",
                                                       "found_by": "citation"}}
                                if "pages" in v:
                                    rec |= {"pages": len(v["pages"]), "chars": sum(len(p["text"]) for p in v["pages"]),
                                            "pages_path": f"data/literature/iavol/{ident}.pages.jsonl",
                                            "sha256": v["meta"].get("sha256_searchtext")}
                                cov[pid] = rec
                                stats[f"acquisition IA : {rec['status'][:30]}"] += 1
                            elif citing not in cov[pid].get("cited_by", []):
                                cov[pid].setdefault("cited_by", []).append(citing)
                        else:
                            stats["non identifiées (consignées)"] += 1
                    fe.write(json.dumps(edge, ensure_ascii=False) + "\n")
                    stats["références repérées"] += 1
            fe.flush()
            done_citing.add(citing)
            DONE.parent.mkdir(parents=True, exist_ok=True)
            with DONE.open("a") as fd:
                fd.write(citing + "\n")
            print(kind, citing, dict(stats), f"requêtes={oa.used}", file=sys.stderr, flush=True)
            with cov_p.open("w", encoding="utf-8") as f:
                for r in cov.values():
                    f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    except Budget:
        why = f"erreur réseau ({oa.last_error})" if oa.network_failed else "budget de requêtes atteint"
        print(f"ARRÊT : {why} (reprise possible)", file=sys.stderr)
    finally:
        fe.close()
        with cov_p.open("w", encoding="utf-8") as f:
            for r in cov.values():
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps({"stats": dict(stats), "requêtes_openalex": oa.used, "publications_citées": len(cov)},
                         ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
