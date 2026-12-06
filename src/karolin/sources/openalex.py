"""Découverte et acquisition de la littérature par OpenAlex (index bibliographique ouvert, gratuit).

Trois entrées :
  * `seeds`  : liste prioritaire du commanditaire (research/bibliography/seeds_commanditaire.json) ;
  * `bib`    : bibliographie Karolin dont le texte n'est pas encore acquis (titre + année) ;
  * `topics` : requêtes thématiques multilingues (diplomatique, sigillographie, chancelleries,
               monogrammes, numismatique, sources narratives, capitulaires, formulaires…), et
               auteurs de référence — pour aller au-delà de la bibliographie Karolin.

Acquisition : pour chaque œuvre, toutes les copies en accès ouvert connues d'OpenAlex (éditeur,
dépôts institutionnels, OpenEdition, figshare…) sont essayées dans l'ordre ; chaque URL et chaque
redirection est soumise à `robots.allowed` (refus respectés, y compris les refus nommant les agents
d'IA et les signaux `ai-train=no`). PDF → texte page par page ; page HTML → lien `citation_pdf_url`
sinon texte de l'article (OpenEdition). Aucune copie n'est cherchée hors des localisations déclarées.

Appariement d'un titre : similarité de Jaccard des mots ≥ 0,8 et année ± 1.
Sorties : research/bibliography/openalex_works.jsonl (métadonnées), coverage_openalex.jsonl,
data/literature/openalex/<W…>.pages.jsonl (gitignoré). Reprise automatique.

Usage : python -m karolin.sources.openalex [seeds|bib|topics|all] [--per-query N]
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmlmod
import json
import re
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from karolin.sources.hal import extract_pages
from karolin.sources.ia_volumes import fold
from karolin.sources.readonly_http import USER_AGENT, get_json
from karolin.sources.robots import allowed

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "openalex"
OA = "https://api.openalex.org"
DECL = "oui (autorisations signées des auteurs déclarées par le commanditaire le 2026-12-06)"
MAX_BYTES = 150 * 2**20

TOPICS = [
    # diplomatique et chancelleries
    "diplômes mérovingiens", "diplômes carolingiens", "chancellerie royale carolingienne", "chancellerie capétienne",
    "actes royaux capétiens", "diplomatique royale", "recognition chancelier diplôme", "monogramme royal diplôme",
    "notes tironiennes", "référendaire mérovingien", "faux diplômes", "actes de Charles le Chauve", "actes de Louis le Pieux",
    "Merowingerurkunden", "Karolingerurkunden", "Königsurkunde Kanzlei", "Diplomatik Frühmittelalter", "Rekognition Kanzler",
    "Carolingian charters", "Merovingian charters", "royal diplomas chancery early medieval", "Ottonian diplomas",
    "Salian chancery", "Anglo-Saxon royal charters", "diplomi regi Italia", "cancelleria regia carolingia",
    "Carolingian capitularies", "Merovingian formularies Marculf", "early medieval documentary culture",
    "papyrus Merovingian", "originaux mérovingiens Archives nationales", "chartes originales antérieures à 1121",
    # sceaux et matrices
    "sceaux mérovingiens", "sceaux carolingiens", "sceau royal capétien", "sigillographie médiévale", "matrice de sceau",
    "légende de sceau", "contre-sceau", "intaille sceau carolingien", "cire sceau médiéval", "Siegel Karolinger",
    "Siegelkunde Königssiegel", "Bulle Karolinger", "medieval seals royal", "seal matrix medieval", "wax seal analysis",
    "Childéric anneau sigillaire", "bulle de plomb carolingienne", "sceaux de majesté",
    # symbolique, monnaies, contexte
    "symbolic language of authority Carolingian", "Carolingian coinage monogram", "monnaies carolingiennes",
    "monnaies mérovingiennes", "Karolingische Münzen", "denier carolingien", "Carolingian royal titles",
    "palais carolingien", "itinéraire royal carolingien", "assemblées carolingiennes", "Carolingian legal culture",
    "Robertiens Capétiens royauté", "Hugh Capet charters", "Philippe Auguste chancellerie", "Saint Louis actes",
    "chancellerie de Philippe le Bel", "Charles V chancellerie", "royal secretaries notaries France Middle Ages",
]
AUTHORS = ["Marie-Adélaïde Nielen", "Agnès Prévost", "Theo Kölzer", "Mark Mersiowsky", "Peter Worm", "Ildar Garipzanov",
           "Geoffrey Koziol", "Olivier Guyotjeannin", "Ghislain Brunel", "Benoît-Michel Tock", "Levi Roach",
           "Simon MacLean", "Sébastien Barret", "Laurent Morelle", "Wolfgang Huschner", "Brigitte Bedos-Rezak",
           "Jean-François Nieus", "Clémence Thévenaz Modestin", "Hartmut Atsma", "Robert-Henri Bautier",
           "Annie Dufour", "Philippe Depreux", "Rosamond McKitterick", "Jennifer R. Davis", "Warren Brown"]
RELEVANT = re.compile(r"diplom|chart|chancel|kanzl|urkund|sceau|sigill|siegel|seal|bull|monogram|tiron|notari|notaire|"
                      r"recogn|rekogn|capitul|kapitul|formul|merov|carol|karol|capet|kapet|otton|salier|salian|roi|rois|"
                      r"king|konig|regn|empir|kaiser|monnai|coin|munz|denier|palais|palat|cancell|acte|actes|scriptor|"
                      r"paleog|palaog|archives", re.I)


MEDIEVAL = re.compile(r"medi|moyen|mittelalter|middle age|carol|karol|merov|capet|kapet|otton|salier|salian|anglo-saxon|"
                      r"frank|franc|roi |rois |king|konig|diplom|chart|chancel|kanzl|urkund|sigill|siegel|sceau|byzant|"
                      r"haut moyen|early medieval|fruh|alto medioevo|medioev|monast|abbaye|abbey|eveque|bishop|capitul|"
                      r"palaeo|paleo|codicol|numism|munz|monnai|coin", re.I)


def abstract_text(w: dict) -> str:
    inv = w.get("abstract_inverted_index") or {}
    pos = sorted((i, k) for k, v in inv.items() for i in v)
    return " ".join(k for _, k in pos)


def jaccard(a: str, b: str) -> float:
    """max(Jaccard, recouvrement du titre le plus court si ≥ 4 mots) : tolère les sous-titres."""
    A = {w for w in re.findall(r"[a-z0-9]+", fold(a)) if len(w) > 2}
    B = {w for w in re.findall(r"[a-z0-9]+", fold(b)) if len(w) > 2}
    if not A or not B:
        return 0.0
    j = len(A & B) / len(A | B)
    m = min(len(A), len(B))
    c = len(A & B) / m if m >= 4 else 0.0
    return max(j, c)


def oa_get(path: str, params: dict) -> dict:
    time.sleep(0.15)
    return get_json(f"{OA}{path}?" + urllib.parse.urlencode(params), timeout=90)


def find_work(title: str, year: int | None) -> tuple[dict | None, float]:
    q = re.sub(r"[^\w\s'-]", " ", title)[:250]
    try:
        res = oa_get("/works", {"search": q, "per-page": 10})["results"]
    except Exception:
        return None, 0.0
    best, sc = None, 0.0
    for w in res:
        s = jaccard(title, w.get("display_name") or "")
        if year and w.get("publication_year") and abs(int(w["publication_year"]) - int(year)) > 1:
            continue
        if s > sc:
            best, sc = w, s
    return (best, sc) if sc >= 0.8 else (None, sc)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok, why = allowed(newurl)
        if not ok:
            raise urllib.error.URLError(f"redirection refusée : {why}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_Redirects)


def fetch(url: str) -> tuple[int, str, bytes, str]:
    """GET avec contrôle robots.txt sur l'URL et sur chaque redirection. → (status, type, corps, url finale)."""
    ok, why = allowed(url)
    if not ok:
        return 0, "", b"", f"refus : {why}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.5"})
    try:
        with _opener.open(req, timeout=180) as r:
            body = r.read(MAX_BYTES + 1)
            return r.status, r.headers.get("Content-Type", ""), body[:MAX_BYTES], r.geturl()
    except urllib.error.HTTPError as e:
        return e.code, "", b"", url
    except Exception as e:
        return 0, "", b"", f"erreur : {str(e)[:150]}"


def html_text(body: bytes) -> str:
    h = body.decode("utf-8", "replace")
    m = re.search(r'(?is)<div[^>]+id="text"[^>]*>(.*?)(<div[^>]+id="(?:notes|bibliography|annexes|endnotes)")', h)
    h = m.group(1) if m else ""
    h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
    t = htmlmod.unescape(re.sub(r"<[^>]+>", " ", h))
    return re.sub(r"\s+", " ", t).strip()


def oa_urls(work: dict) -> list[str]:
    urls = []
    for loc in [work.get("best_oa_location") or {}] + (work.get("locations") or []):
        if not loc or not loc.get("is_oa"):
            continue
        for u in (loc.get("pdf_url"), loc.get("landing_page_url")):
            if u and u not in urls:
                urls.append(u)
    return urls


def acquire(work: dict, extra_urls: list[str] | None = None, key: str | None = None) -> dict:
    wid = key or work["id"].rsplit("/", 1)[-1]
    urls = [u for u in (extra_urls or []) if u] + (oa_urls(work) if work else [])
    return acquire_urls(urls, wid)


def acquire_urls(urls: list[str], wid: str) -> dict:
    out = LIT / f"{wid}.pages.jsonl"
    if out.exists():
        rows = [json.loads(l) for l in out.open(encoding="utf-8")]
        return {"status": "texte extrait", "doc_id": wid, "via": "cache", "pages": len(rows),
                "chars": sum(len(r["text"]) for r in rows)}
    urls = list(dict.fromkeys(urls))
    tried = []
    for u in urls[:8]:
        st, ctype, body, final = fetch(u)
        tried.append({"url": u[:200], "status": st, "note": final if st == 0 else None})
        if st != 200:
            continue
        if body.startswith(b"%PDF"):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.pdf"
                p.write_bytes(body)
                pages = extract_pages(p)
            chars = sum(len(t) for t in pages)
            if chars < max(500, 100 * len(pages)):
                tried[-1]["note"] = "PDF sans couche texte suffisante"
                continue
            LIT.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                for i, t in enumerate(pages, 1):
                    f.write(json.dumps({"page": i, "label": None, "text": t}, ensure_ascii=False) + "\n")
            return {"status": "texte extrait", "doc_id": wid, "via": final, "sha256": hashlib.sha256(body).hexdigest(),
                    "pages": len(pages), "chars": chars, "tried": tried}
        if "html" in ctype:
            m = re.search(rb'<meta[^>]+name="citation_pdf_url"[^>]+content="([^"]+)"', body)
            if m:
                pu = urllib.parse.urljoin(final, htmlmod.unescape(m.group(1).decode()))
                if pu not in urls:
                    urls.append(pu)
            t = html_text(body)
            if len(t) > 3000:
                LIT.mkdir(parents=True, exist_ok=True)
                with out.open("w", encoding="utf-8") as f:
                    f.write(json.dumps({"page": 1, "label": None, "text": t}, ensure_ascii=False) + "\n")
                return {"status": "texte extrait", "doc_id": wid, "via": final + " (HTML)",
                        "sha256": hashlib.sha256(t.encode()).hexdigest(), "pages": 1, "chars": len(t), "tried": tried}
    return {"status": "localisé (aucune copie ouverte accessible)" if urls else "localisé (aucune copie en accès ouvert connue)",
            "doc_id": wid, "tried": tried}


def pub_record(w: dict) -> dict:
    return {"title": w.get("display_name"), "authors": "; ".join(a["author"]["display_name"] for a in w.get("authorships", [])[:20]),
            "year": str(w.get("publication_year") or ""), "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "url": w.get("doi") or w["id"], "category": w.get("type"), "openalex": w["id"], "language": w.get("language")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all")
    ap.add_argument("--per-query", type=int, default=200)
    a = ap.parse_args(argv)
    BIB.mkdir(parents=True, exist_ok=True)
    cov_p, works_p = BIB / "coverage_openalex.jsonl", BIB / "openalex_works.jsonl"
    done = {}
    if cov_p.exists():
        for l in cov_p.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["pub_id"]] = r
    seen_w = {r.get("doc_id") for r in done.values()}
    fw = works_p.open("a", encoding="utf-8")
    counts: dict[str, int] = {}

    def record(pub_id: str, w: dict | None, extra: dict, new_pub: bool):
        rec = {"pub_id": pub_id, "rights": {"C": "oui", "S": "oui (copie privée, non redistribuée)", "E": DECL, "R": "non",
               "basis": "copie en accès ouvert déclarée par OpenAlex"}} | extra
        if w is not None:
            fw.write(json.dumps({"pub_id": pub_id, "work": {k: w.get(k) for k in ("id", "doi", "display_name", "publication_year",
                     "type", "language", "open_access", "best_oa_location", "locations", "authorships", "primary_location")}},
                     ensure_ascii=False) + "\n")
            if new_pub:
                rec["publication"] = pub_record(w)
        done[pub_id] = rec
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        with cov_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        print(pub_id, rec["status"], rec.get("via", "")[:90], file=sys.stderr)

    if a.what in ("seeds", "all"):
        for s in json.loads((BIB / "seeds_commanditaire.json").read_text())["items"]:
            if done.get(s["id"], {}).get("status") == "texte extrait":
                continue
            w, sc = find_work(s["title"], s.get("year"))
            seed_url = re.sub(r"[?&]utm_[^&]*", "", s.get("url") or "")
            key = "seed-" + s["id"].split(":")[-1]
            res = acquire(w, [seed_url], key=key)
            res["match_score"] = round(sc, 2)
            pub = (pub_record(w) if w else {k: s.get(k) for k in ("title", "authors", "year", "url")}) | {"category": "liste du commanditaire"}
            if not w and res["status"] != "texte extrait":
                res["status"] += " ; absent d'OpenAlex ou titre non apparié"
            record(s["id"], w, res | {"publication": pub}, False)
    if a.what in ("bib", "all"):
        con = sqlite3.connect(DB)
        rows = con.execute("SELECT id, title, year FROM publication WHERE access_status NOT LIKE 'texte extrait%' "
                           "AND id NOT LIKE 'pub:iavol:%' AND id NOT LIKE 'pub:oa:%'").fetchall()
        for pid, title, year in rows:
            if pid in done or not title:
                continue
            m = re.search(r"\d{4}", str(year or ""))
            w, sc = find_work(title, int(m.group()) if m else None)
            if not w:
                record(pid, None, {"status": "localisé (absent d'OpenAlex ou titre non apparié)", "match_score": round(sc, 2)}, False)
                continue
            record(pid, w, acquire(w) | {"match_score": round(sc, 2)}, False)
    if a.what in ("topics", "all"):
        queries = [("search", t) for t in TOPICS]
        for name in AUTHORS:
            try:
                au = oa_get("/authors", {"search": name, "per-page": 1})["results"]
            except Exception:
                au = []
            if au:
                queries.append(("author", au[0]["id"].rsplit("/", 1)[-1]))
        for kind, q in queries:
            cursor, n = "*", 0
            while cursor and n < a.per_query:
                params = {"per-page": 100, "cursor": cursor}
                params |= {"search": q} if kind == "search" else {"filter": f"authorships.author.id:{q}"}
                try:
                    d = oa_get("/works", params)
                except Exception as e:
                    print("requête en échec", q, str(e)[:120], file=sys.stderr)
                    break
                for w in d["results"]:
                    n += 1
                    wid = w["id"].rsplit("/", 1)[-1]
                    if wid in seen_w:
                        continue
                    title = w.get("display_name") or ""
                    blob = fold(title + " " + abstract_text(w))
                    if not RELEVANT.search(fold(title)) or not MEDIEVAL.search(blob):
                        continue
                    seen_w.add(wid)
                    record(f"pub:oa:{wid}", w, acquire(w), True)
                cursor = d["meta"].get("next_cursor")
    fw.close()
    with cov_p.open("w", encoding="utf-8") as f:          # dédoublonnage final (dernier état)
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
