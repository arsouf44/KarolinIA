"""Persée : métadonnées et licences par document via le point d'accès ouvert data.persee.fr (SPARQL).

Constat (2026-12-06) : le robots.txt de www.persee.fr interdit l'exploration automatisée aux
robots génériques (`User-agent: * / Disallow: /`). Le projet le respecte : AUCUN texte intégral
n'est téléchargé automatiquement depuis www.persee.fr. data.persee.fr (robots : Allow) expose
les métadonnées et la licence de chaque document (souvent CC BY-NC-SA 3.0 FR), ce qui permet
d'établir le registre des droits. L'acquisition du texte intégral exige une autorisation de
Persée (corpus pour la fouille) ou un dépôt manuel : voir registers/BLOCKED_ACCESS.md.

Usage : python -m karolin.sources.persee
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.parse
from pathlib import Path

from karolin.sources.readonly_http import get_json

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
BIB = ROOT / "research" / "bibliography"
SPARQL = "https://data.persee.fr/sparql"
DOC = re.compile(r"persee\.fr/doc/([A-Za-z0-9_.-]+)")
BLOCKED = ("localisé (texte intégral non acquis : exploration automatisée de www.persee.fr refusée "
           "par robots.txt — autorisation Persée requise)")


def doc_id(url: str) -> str | None:
    m = DOC.search(url or "")
    return m.group(1) if m else None


def rights_for(lic: str | None) -> dict:
    lic_l = (lic or "").lower()
    if "creativecommons.org" in lic_l:
        r = "oui (non commercial, mêmes conditions)" if "-nc-sa" in lic_l else (
            "oui (non commercial)" if "-nc" in lic_l else "oui (attribution)")
        return {"C": "oui", "S": "oui", "E": "oui (licence ouverte ; acquisition bloquée)", "R": r, "basis": lic}
    return {"C": "oui", "S": "?", "E": "?", "R": "?", "basis": lic or "licence non exposée par data.persee.fr"}


def fetch(ids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(ids), 20):
        chunk = ids[i:i + 20]
        values = " ".join(f"<http://data.persee.fr/doc/{d}#Web>" for d in chunk)
        q = f"""PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX bibo: <http://purl.org/ontology/bibo/>
SELECT ?d (SAMPLE(?lic) AS ?licence) (SAMPLE(?n) AS ?pages) (SAMPLE(?lang) AS ?language)
       (SAMPLE(?ps) AS ?pageStart) (SAMPLE(?pe) AS ?pageEnd) (SAMPLE(?cit) AS ?citation)
WHERE {{ VALUES ?d {{ {values} }}
  OPTIONAL {{ ?d dcterms:license ?lic }} OPTIONAL {{ ?d bibo:numPages ?n }}
  OPTIONAL {{ ?d dcterms:language ?lang }} OPTIONAL {{ ?d bibo:pageStart ?ps }}
  OPTIONAL {{ ?d bibo:pageEnd ?pe }} OPTIONAL {{ ?d dcterms:bibliographicCitation ?cit }}
  FILTER EXISTS {{ ?d ?p ?o }} }} GROUP BY ?d"""
        url = SPARQL + "?" + urllib.parse.urlencode({"query": q, "format": "application/sparql-results+json"})
        data = get_json(url, headers={"Accept": "application/sparql-results+json"}, timeout=90)
        for b in data["results"]["bindings"]:
            d = b["d"]["value"].split("/doc/")[1].split("#")[0]
            out[d] = {k: v["value"] for k, v in b.items() if k != "d"}
        time.sleep(0.5)
    return out


def main() -> None:
    con = sqlite3.connect(DB)
    pubs = [(pid, url) for pid, url in con.execute("SELECT id, url FROM publication") if doc_id(url or "")]
    ids = sorted({doc_id(u) for _, u in pubs})
    meta = fetch(ids)
    BIB.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with (BIB / "persee_metadata.jsonl").open("w", encoding="utf-8") as fm, \
         (BIB / "coverage_persee.jsonl").open("w", encoding="utf-8") as fc:
        for pid, url in pubs:
            d = doc_id(url)
            m = meta.get(d)
            fm.write(json.dumps({"pub_id": pid, "doc_id": d, "url": url, "found": m is not None, "meta": m},
                                ensure_ascii=False, sort_keys=True) + "\n")
            st = BLOCKED if m else "inaccessible (document absent de data.persee.fr)"
            counts[st[:40]] = counts.get(st[:40], 0) + 1
            fc.write(json.dumps({"pub_id": pid, "doc_id": d, "url": url, "status": st,
                                 "rights": rights_for((m or {}).get("licence")),
                                 "pages": int(m["pages"]) if m and m.get("pages", "").isdigit() else None},
                                ensure_ascii=False, sort_keys=True) + "\n")
    lic: dict[str, int] = {}
    for m in meta.values():
        lic[m.get("licence", "—")] = lic.get(m.get("licence", "—"), 0) + 1
    print(f"{len(pubs)} publications Persée, {len(ids)} documents, {len(meta)} trouvés sur data.persee.fr")
    print(json.dumps({"statuts": counts, "licences": lic}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
