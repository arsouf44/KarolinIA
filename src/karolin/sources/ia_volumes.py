"""Volumes anciens de revues et de recueils sur Internet Archive → articles de la bibliographie.

Persée refuse l'exploration automatisée (robots.txt, `User-agent: * / Disallow: /`). Les articles
anciens qu'il diffuse figurent aussi dans les volumes numérisés en entier sur Internet Archive,
qui autorise l'accès automatisé. Pour chaque article Persée (revue, tome, année, pages imprimées) :

1. recherche des volumes IA de la revue (API advancedsearch) et appariement par tome ou année ;
2. lecture de la couche OCR page par page : `<id>_hocr_searchtext.txt.gz` + `<id>_hocr_pageindex.json.gz`
   (entrée i = feuillet i ; vérifié empiriquement : la page imprimée lue dans l'OCR concorde avec
   `<id>_page_numbers.json` au décalage 0) ;
3. localisation des pages imprimées de début et de fin par `<id>_page_numbers.json` (étiquette
   exacte, sinon interpolation entre deux étiquettes encadrantes sans planche intercalée) ;
4. **contrôle de contenu** : les mots distinctifs du titre Persée doivent se trouver sur la page de
   début (± 1 feuillet) — score ≥ 0,5 et au moins 2 mots ; sinon l'article n'est PAS découpé
   (« volume acquis, article non localisé ») plutôt que d'attribuer un texte douteux.

Le volume entier entre aussi en mémoire (`pub:iavol:<id>`) : il contient le reste de la
littérature du domaine (comptes rendus, chroniques, autres articles).

Pages : `page` = numéro de feuillet IA (leafNum), `label` = pagination imprimée si établie.
Droits : même règle que `internet_archive.rights_for` (domaine public, licence ouverte, ou
autorisations des auteurs déclarées par le commanditaire le 2026-12-06) ; R = non hors domaine public.

Usage : python -m karolin.sources.ia_volumes [--before 1960] [--limit-volumes N]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.parse
from pathlib import Path

from karolin.sources.internet_archive import rights_for
from karolin.sources.readonly_http import get_json, request
from karolin.sources.robots import allowed

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "iavol"
STOP = set("""avec dans des du de la le les un une et en sur pour par aux au ses son leur leurs
cette cettes celui celle ceux entre sous vers chez plus mais sont été être fait faite comme tome
année annee pages paris librairie editeur éditeur publiés publiees publiées publié publie
recueil histoire études etudes siecle siècle siecles siècles nouvelle nouvelles quelques""".split())

# Requêtes IA pour les revues dont le titre Persée ne suffit pas.
QUERIES = {
    "shf": 'creator:(Molinier) AND title:("sources de l\'histoire de France")',
    "crai": 'title:("comptes rendus") AND title:(inscriptions) AND title:(belles)',
    "bcrh": 'title:("commission royale d\'histoire")',
}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def tokens(s: str, minlen: int = 5) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+", fold(s)):
        if len(w) >= minlen and w not in STOP and w not in out:
            out.append(w)
    return out


ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman(s: str) -> int | None:
    s = s.upper()
    if not s or any(c not in ROMAN for c in s):
        return None
    n = 0
    for a, b in zip(s, s[1:] + " "):
        v = ROMAN[a]
        n += -v if b in ROMAN and ROMAN[b] > v else v
    return n


def parse_doc(r: dict) -> dict | None:
    m = re.match(r"([a-z]+)_[\dx-]+_(\d{4})_num_(\d+)_", r["doc_id"])
    cit = r["meta"].get("citation", "")
    if not m or " In: " not in cit:
        return None
    code, year, tome = m.group(1), int(m.group(2)), int(m.group(3))
    head, venue_part = cit.split(" In: ", 1)
    title = re.sub(r"^\d+\.\s*", "", head)
    if code == "shf":
        mm = re.search(r"\(1494\)\. ([IVX]+)\.", venue_part)
        tome = roman(mm.group(1)) if mm else (6 if year == 1906 else tome)
        venue = "Molinier, Les sources de l'histoire de France"
    else:
        venue = re.split(r"[,.]\s+(?=tome|Tome|TOME|\d|N°|N\.|n°|année|Volume|volume|Deuxième|Fascicule|[A-ZÉ][a-zéû]+ \d{4})",
                         venue_part, maxsplit=1)[0].strip(" .,")
    try:
        ps, pe = int(r["meta"]["pageStart"]), int(r["meta"].get("pageEnd") or r["meta"]["pageStart"])
    except (KeyError, ValueError):
        return None
    return {"doc_id": r["doc_id"], "pub_id": r["pub_id"], "code": code, "year": year, "tome": tome,
            "venue": venue, "title": title, "ps": ps, "pe": max(ps, pe), "citation": cit}


def vol_numbers(vol: str | None) -> tuple[set[int], set[int], bool]:
    """(tomes, années, série explicite) d'un champ `volume` IA : '63', 'v.6 (1894)', '36-37', '4e s., 24'."""
    v = str(vol or "")
    years = {int(y) for y in re.findall(r"\b(1[6-9]\d\d)\b", v)}
    rest = re.sub(r"\b1[6-9]\d\d\b", " ", v)
    tomes: set[int] = set()
    for a, b in re.findall(r"\b(\d{1,3})\s*-\s*(\d{1,3})\b", rest):
        if int(a) <= int(b) <= int(a) + 10:
            tomes |= set(range(int(a), int(b) + 1))
    tomes |= {int(x) for x in re.findall(r"\b(\d{1,3})\b", rest)}
    series = bool(re.search(r"\bs[ée]r|\bs\.|n\.\s*s\.|nouv", v, re.I))
    return tomes, years, series


def ia_search(q: str) -> list[dict]:
    u = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(
        {"q": f"({q}) AND mediatype:texts", "fl[]": ["identifier", "title", "volume", "year", "date"],
         "rows": 2000, "output": "json"}, doseq=True)
    return get_json(u, timeout=120)["response"]["docs"]


def venue_query(d: dict) -> str:
    if d["code"] in QUERIES:
        return QUERIES[d["code"]]
    main = re.split(r"\s+[:(]\s*", d["venue"])[0]
    main = main.replace('"', " ")
    return f'title:("{main}")'


def load_volume(ident: str) -> dict:
    """Texte page par page d'un volume IA (mis en cache dans data/literature/iavol/)."""
    out = LIT / f"{ident}.pages.jsonl"
    meta_p = LIT / f"{ident}.meta.json"
    if out.exists() and meta_p.exists():
        pages = [json.loads(l) for l in out.open(encoding="utf-8")]
        return {"pages": pages, "meta": json.loads(meta_p.read_text())}
    d = get_json(f"https://archive.org/metadata/{ident}", timeout=60)
    m = d.get("metadata") or {}
    files = {f["name"]: f for f in d.get("files", [])}
    info = {"ident": ident, "meta": {k: m.get(k) for k in ("title", "volume", "date", "year", "creator",
            "publisher", "licenseurl", "possible-copyright-status", "access-restricted-item", "imagecount")}}
    if str(m.get("access-restricted-item", "")).lower() == "true":
        info["status"] = "prêt contrôlé (non contourné)"
        return {"meta": info}
    names = {s: f"{ident}{s}" for s in ("_hocr_searchtext.txt.gz", "_hocr_pageindex.json.gz", "_page_numbers.json")}
    if not all(n in files for n in names.values()):
        info["status"] = "pas de couche OCR paginée (hOCR)"
        return {"meta": info}
    blobs = {}
    for s, n in names.items():
        url = f"https://archive.org/download/{ident}/{urllib.parse.quote(n)}"
        ok, why = allowed(url)
        if not ok:
            info["status"] = f"refusé : {why}"
            return {"meta": info}
        st, _, b = request(url, timeout=300)
        if st != 200:
            info["status"] = f"inaccessible (HTTP {st})"
            return {"meta": info}
        blobs[s] = b
        time.sleep(0.4)
    text = gzip.decompress(blobs["_hocr_searchtext.txt.gz"]).decode("utf-8", "replace")
    index = json.loads(gzip.decompress(blobs["_hocr_pageindex.json.gz"]))
    labels = {p["leafNum"]: (p.get("pageNumber") or None) for p in json.loads(blobs["_page_numbers.json"]).get("pages", [])}
    pages = [{"page": i, "label": labels.get(i), "text": text[a:b]} for i, (a, b, *_) in enumerate(index)]
    LIT.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    info["sha256_searchtext"] = hashlib.sha256(blobs["_hocr_searchtext.txt.gz"]).hexdigest()
    info["status"] = "texte extrait"
    meta_p.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return {"pages": pages, "meta": info}


def leaf_of(pages: list[dict], target: int) -> tuple[int | None, str]:
    lab = [(p["page"], int(p["label"])) for p in pages if p.get("label") and str(p["label"]).isdigit()]
    for leaf, n in lab:
        if n == target:
            return leaf, "étiquette exacte"
    before = [(l, n) for l, n in lab if n < target]
    after = [(l, n) for l, n in lab if n > target]
    if before and after:
        (l1, n1), (l2, n2) = max(before, key=lambda x: x[1]), min(after, key=lambda x: x[1])
        if l2 - l1 == n2 - n1:
            return l1 + (target - n1), "interpolé (étiquettes encadrantes concordantes)"
    return None, "page imprimée non localisée"


def validate(d: dict, pages: list[dict], leaf: int) -> tuple[float, list[str]]:
    words = tokens(d["title"]) or tokens(d["title"], 4)
    if not words:
        return 0.0, []
    by_leaf = {p["page"]: p for p in pages}
    txt = fold(" ".join(by_leaf[k]["text"] for k in (leaf - 1, leaf, leaf + 1) if k in by_leaf))
    txt = re.sub(r"[^a-z]+", " ", txt)
    found = [w for w in words if f" {w}" in f" {txt}"]
    return len(found) / len(words), found


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=int, default=1960, help="années de publication < N")
    ap.add_argument("--limit-volumes", type=int, default=0)
    a = ap.parse_args(argv)
    docs = [d for d in (parse_doc(json.loads(l)) for l in (BIB / "persee_metadata.jsonl").open(encoding="utf-8"))
            if d and d["year"] < a.before]
    groups = collections.defaultdict(list)
    for d in docs:
        groups[venue_query(d)].append(d)
    print(f"{len(docs)} articles Persée avant {a.before}, {len(groups)} requêtes de revue", file=sys.stderr)
    BIB.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    vols_done: dict[str, dict] = {}
    n_vol = 0
    with (BIB / "coverage_iavol.jsonl").open("w", encoding="utf-8") as fc, \
         (BIB / "iavol_matches.jsonl").open("w", encoding="utf-8") as fmatch:
        for q, ds in sorted(groups.items(), key=lambda x: -len(x[1])):
            try:
                cands = ia_search(q)
            except Exception as e:
                for d in ds:
                    counts["recherche IA en échec"] += 1
                    fmatch.write(json.dumps({"doc_id": d["doc_id"], "status": f"recherche IA en échec ({str(e)[:120]})"},
                                            ensure_ascii=False) + "\n")
                continue
            time.sleep(0.5)
            parsed = [(c, *vol_numbers(c.get("volume"))) for c in cands]
            for d in ds:
                rec = {"doc_id": d["doc_id"], "pub_id": d["pub_id"], "venue": d["venue"], "tome": d["tome"],
                       "year": d["year"], "pages": [d["ps"], d["pe"]], "query": q, "tried": []}
                ordered = sorted(
                    [c for c, tomes, years, series in parsed
                     if (d["tome"] in tomes and not series) or d["year"] in years
                     or (d["tome"] in tomes and d["year"] in years)],
                    key=lambda c: (len(vol_numbers(c.get("volume"))[0]) != 1, c["identifier"].endswith("goog")))
                best = None
                for c in ordered[:4]:
                    ident = c["identifier"]
                    if ident not in vols_done:
                        if a.limit_volumes and n_vol >= a.limit_volumes:
                            break
                        try:
                            vols_done[ident] = load_volume(ident)
                        except Exception as e:
                            vols_done[ident] = {"meta": {"status": f"erreur ({str(e)[:120]})"}}
                        n_vol += 1
                    v = vols_done[ident]
                    if "pages" not in v:
                        rec["tried"].append({"ident": ident, "status": v["meta"].get("status")})
                        continue
                    leaf, how = leaf_of(v["pages"], d["ps"])
                    if leaf is None:
                        rec["tried"].append({"ident": ident, "status": how})
                        continue
                    score, found = validate(d, v["pages"], leaf)
                    rec["tried"].append({"ident": ident, "leaf": leaf, "how": how, "score": round(score, 2), "found": found})
                    if score >= 0.5 and len(found) >= min(2, len(tokens(d["title"]) or tokens(d["title"], 4))):
                        best = (ident, v, leaf, how, score)
                        break
                if not best:
                    rec["status"] = ("aucun volume IA apparié" if not ordered else
                                     "volume acquis, article non localisé ou non vérifié")
                else:
                    ident, v, leaf, how, score = best
                    leaf_end, how_end = leaf_of(v["pages"], d["pe"])
                    if leaf_end is None or leaf_end < leaf or leaf_end - leaf > 3 * (d["pe"] - d["ps"]) + 4:
                        leaf_end, how_end = leaf + (d["pe"] - d["ps"]), "déduit de la page de début"
                    sub = [p for p in v["pages"] if leaf <= p["page"] <= leaf_end]
                    out = LIT / f"{d['doc_id']}.pages.jsonl"
                    with out.open("w", encoding="utf-8") as f:
                        for p in sub:
                            f.write(json.dumps(p, ensure_ascii=False) + "\n")
                    rec.update(status="texte extrait", ident=ident, leaves=[leaf, leaf_end], how=[how, how_end],
                               score=round(score, 2))
                    chars = sum(len(p["text"]) for p in sub)
                    meta = v["meta"].get("meta") or {}
                    fc.write(json.dumps({
                        "pub_id": d["pub_id"], "doc_id": d["doc_id"], "status": "texte extrait",
                        "rights": rights_for(meta | {"date": meta.get("date") or str(d["year"])}),
                        "sha256": v["meta"].get("sha256_searchtext"), "pages": len(sub), "chars": chars,
                        "witness": {"source": "Internet Archive", "ident": ident, "leaves": [leaf, leaf_end],
                                    "url": f"https://archive.org/details/{ident}", "validation_score": round(score, 2),
                                    "localisation": [how, how_end]}}, ensure_ascii=False, sort_keys=True) + "\n")
                counts[rec["status"]] += 1
                fmatch.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fmatch.flush(); fc.flush()
            print(f"{q[:70]} : {len(ds)} articles ; cumul {dict(counts)}", file=sys.stderr)
        # Volumes entiers : publications à part entière
        for ident, v in sorted(vols_done.items()):
            if "pages" not in v:
                continue
            meta = v["meta"].get("meta") or {}
            fc.write(json.dumps({
                "pub_id": f"pub:iavol:{ident}", "doc_id": ident, "status": "texte extrait",
                "rights": rights_for(meta), "sha256": v["meta"].get("sha256_searchtext"),
                "pages": len(v["pages"]), "chars": sum(len(p["text"]) for p in v["pages"]),
                "publication": {"title": " — ".join(x for x in (meta.get("title"), meta.get("volume") and f"vol. {meta['volume']}") if x),
                                "authors": meta.get("creator") if isinstance(meta.get("creator"), str) else "; ".join(meta.get("creator") or []),
                                "year": str(meta.get("year") or meta.get("date") or "")[:4], "venue": "Internet Archive",
                                "url": f"https://archive.org/details/{ident}", "category": "volume"}},
                ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"articles": dict(counts), "volumes": sum(1 for v in vols_done.values() if "pages" in v),
                      "volumes_sans_texte": collections.Counter(v["meta"].get("status") for v in vols_done.values()
                                                                if "pages" not in v)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
