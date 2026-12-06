"""Acquisition légale de la littérature déposée dans HAL.

Étapes (toutes en lecture, GET) :
  1. `metadata`  : identifiants HAL extraits des URL de la bibliographie Karolin → API HAL
                   (licence déclarée, type de dépôt, fichier principal).
  2. `download`  : textes intégraux déposés (submitType_s = file) → data/literature/hal/<halId>.pdf
                   (gitignoré), sha256, nombre de pages.
  3. `extract`   : texte page par page (pdftotext) → data/literature/hal/<halId>.pages.jsonl
  4. `coverage`  : registre research/bibliography/coverage_hal.jsonl (statut + droits C/S/E/R).

Droits (cf. registers/RIGHTS.md) :
  - licence Creative Commons → C, S, E = oui (licence), R = selon licence ;
  - autorisation HAL par défaut (hal-authorisation) ou licence absente → C, S = oui (copie privée),
    E = oui sur la base des autorisations des auteurs déclarées par le commanditaire (2026-12-06),
    R = non (jamais de redistribution publique des textes) ;
  - notice sans fichier → « localisé (notice seule) ».
Les textes intégraux ne sont jamais versionnés dans ce dépôt public.

ACCÈS SUSPENDU (2026-12-06, décision D-013) : le robots.txt de HAL (hal.science, redirigé vers
/robots) refuse nommément les agents d'IA (anthropic-ai, ClaudeBot). Ce contrôle n'avait pas été
fait lors de la première acquisition : les textes alors acquis sont mis à l'écart
(data/literature/_quarantaine/hal, exclus de la mémoire et de l'entraînement) et seront
réacquis par CORE, qui moissonne HAL et autorise le téléchargement de sa copie par son API
quand la source d'origine est inaccessible. Les commandes réseau refusent désormais de s'exécuter
tant que `robots.allowed` refuse.

Usage : python -m karolin.sources.hal [metadata|download|extract|coverage|all]
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from karolin.sources.readonly_http import get_json, request

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "hal"
QUARANTINE = ROOT / "data" / "literature" / "_quarantaine" / "hal"
SET_ASIDE = ("mis à l'écart : acquis par robot alors que le robots.txt de HAL refuse nommément les agents "
             "d'IA — exclu de la mémoire et de l'entraînement, à réacquérir par CORE")


def _network_allowed() -> bool:
    from karolin.sources.robots import allowed
    ok, why = allowed("https://hal.science/")
    if not ok:
        print(f"REFUS : accès automatisé à HAL non autorisé ({why}). Voie légitime : karolin.sources.core.",
              file=sys.stderr)
    return ok
API = "https://api.archives-ouvertes.fr/search/"
FIELDS = ("halId_s,title_s,authFullName_s,producedDateY_i,docType_s,language_s,licence_s,"
          "openAccess_bool,submitType_s,fileMain_s,files_s,doiId_s,uri_s,journalTitle_s,"
          "bookTitle_s,keyword_s")
HAL_ID = re.compile(r"/([a-z][a-z0-9]*-\d{6,8})(?:v\d+)?(?:/|$)", re.I)


def hal_id_from_url(url: str) -> str | None:
    if not url or "hal" not in url:
        return None
    m = HAL_ID.search(urllib.parse.urlparse(url).path)
    return m.group(1).lower() if m else None


def publications_with_hal() -> list[dict]:
    con = sqlite3.connect(DB)
    out = []
    for pid, url, title in con.execute("SELECT id, url, title FROM publication"):
        h = hal_id_from_url(url or "")
        if h:
            out.append({"pub_id": pid, "url": url, "hal_id": h, "title": title})
    return out


DECL = ("oui (autorisations signées des auteurs déclarées par le commanditaire le 2026-12-06 ; "
        "registers/RIGHTS.md)")


def rights_for(meta: dict | None) -> dict:
    if not meta:
        return {"C": "?", "S": "?", "E": "?", "R": "?", "basis": "métadonnées HAL introuvables"}
    lic = (meta.get("licence_s") or "").lower()
    has_file = meta.get("submitType_s") == "file" and meta.get("fileMain_s")
    if not has_file:
        return {"C": "notice", "S": "non applicable", "E": "non applicable", "R": "non applicable",
                "basis": "dépôt sans fichier (notice seule)"}
    if "creativecommons.org" in lic or "etalab" in lic:
        r = "oui (attribution, mêmes conditions)" if "/by-sa" in lic else (
            "oui (non commercial)" if "-nc" in lic else ("oui (sans modification)" if "-nd" in lic else "oui (attribution)"))
        return {"C": "oui", "S": "oui", "E": "oui (licence ouverte)", "R": r, "basis": meta.get("licence_s")}
    return {"C": "oui", "S": "oui (copie privée, non redistribuée)", "E": DECL, "R": "non",
            "basis": meta.get("licence_s") or "aucune licence déclarée (droit d'auteur)"}


def cmd_metadata() -> Path | None:
    if not _network_allowed():
        return None
    pubs = publications_with_hal()
    ids = sorted({p["hal_id"] for p in pubs})
    found: dict[str, dict] = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        q = "halId_s:(" + " OR ".join(chunk) + ")"
        url = f"{API}?q={urllib.parse.quote(q)}&fl={FIELDS}&rows=100&wt=json"
        data = get_json(url)
        for d in data["response"]["docs"]:
            found[d["halId_s"].lower()] = d
        time.sleep(0.5)
    BIB.mkdir(parents=True, exist_ok=True)
    out = BIB / "hal_metadata.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for p in pubs:
            m = found.get(p["hal_id"])
            f.write(json.dumps({**p, "found": m is not None, "meta": m}, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(pubs)} publications HAL, {len(ids)} identifiants, {len(found)} trouvés -> {out}")
    return out


def _load_meta() -> list[dict]:
    return [json.loads(l) for l in (BIB / "hal_metadata.jsonl").open(encoding="utf-8")]


def cmd_download(max_mb: int = 200) -> None:
    if not _network_allowed():
        return
    LIT.mkdir(parents=True, exist_ok=True)
    log = BIB / "hal_acquisition.jsonl"
    done = {}
    if log.exists():
        for l in log.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["hal_id"]] = r
    seen = set()
    with log.open("a", encoding="utf-8") as f:
        for rec in _load_meta():
            m, h = rec.get("meta"), rec["hal_id"]
            if h in seen or not m or m.get("submitType_s") != "file" or not m.get("fileMain_s"):
                continue
            seen.add(h)
            pdf = LIT / f"{h}.pdf"
            if h in done and done[h].get("status") == "acquis" and pdf.exists():
                continue
            t0 = time.time()
            try:
                status, headers, body = request(m["fileMain_s"], timeout=180)
            except Exception as e:  # réseau
                r = {"hal_id": h, "status": "échec", "error": str(e)[:200]}
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                continue
            ctype = headers.get("Content-Type", headers.get("content-type", ""))
            if status != 200 or not body.startswith(b"%PDF"):
                r = {"hal_id": h, "status": "inaccessible", "http": status, "content_type": ctype}
            elif len(body) > max_mb * 2**20:
                r = {"hal_id": h, "status": "trop volumineux", "bytes": len(body)}
            else:
                pdf.write_bytes(body)
                r = {"hal_id": h, "status": "acquis", "bytes": len(body),
                     "sha256": hashlib.sha256(body).hexdigest(), "url": m["fileMain_s"],
                     "seconds": round(time.time() - t0, 1)}
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(h, r["status"], r.get("bytes", ""))
            time.sleep(1.0)


def extract_pages(pdf: Path) -> list[str]:
    txt = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True,
                         timeout=600).stdout.decode("utf-8", "replace")
    pages = txt.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def cmd_extract() -> None:
    for pdf in sorted(LIT.glob("*.pdf")):
        out = pdf.with_suffix(".pages.jsonl")
        if out.exists():
            continue
        pages = extract_pages(pdf)
        with out.open("w", encoding="utf-8") as f:
            for i, t in enumerate(pages, 1):
                f.write(json.dumps({"page": i, "text": t}, ensure_ascii=False) + "\n")
        chars = sum(len(t) for t in pages)
        print(pdf.stem, len(pages), "pages", chars, "caractères", "(SANS COUCHE TEXTE ?)" if chars < 500 else "")


def cmd_coverage() -> Path:
    acq = {}
    p = BIB / "hal_acquisition.jsonl"
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l); acq[r["hal_id"]] = r
    out = BIB / "coverage_hal.jsonl"
    counts: dict[str, int] = {}
    with out.open("w", encoding="utf-8") as f:
        for rec in _load_meta():
            h, m = rec["hal_id"], rec.get("meta")
            pages = LIT / f"{h}.pages.jsonl"
            a = acq.get(h, {})
            if not m:
                st = "inaccessible (métadonnées introuvables)"
            elif m.get("submitType_s") != "file":
                st = "localisé (notice seule)"
            elif a.get("status") == "acquis" and (QUARANTINE / f"{h}.pages.jsonl").exists() or \
                    a.get("status") == "acquis" and (QUARANTINE / f"{h}.pdf").exists():
                st = SET_ASIDE
            elif a.get("status") == "acquis" and pages.exists():
                n = sum(1 for _ in pages.open(encoding="utf-8"))
                chars = sum(len(json.loads(l)["text"]) for l in pages.open(encoding="utf-8"))
                st = "texte extrait" if chars >= max(500, 100 * n) else "acquis (couche texte absente ou insuffisante : OCR requis)"
                a = {**a, "pages": n, "chars": chars}
            elif a.get("status") == "acquis":
                st = "acquis"
            elif a.get("status") == "inaccessible" and a.get("http") == 200:
                st = f"média non textuel ({a.get('content_type')}) : non traité"
            else:
                st = a.get("status", "localisé (texte intégral non encore téléchargé)")
            counts[st] = counts.get(st, 0) + 1
            f.write(json.dumps({"pub_id": rec["pub_id"], "hal_id": h, "url": rec["url"], "status": st,
                                "rights": rights_for(m), "sha256": a.get("sha256"), "pages": a.get("pages"),
                                "chars": a.get("chars")}, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(counts, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("metadata", "all"):
        cmd_metadata()
    if cmd in ("download", "all"):
        cmd_download()
    if cmd in ("extract", "all"):
        cmd_extract()
    if cmd in ("coverage", "all"):
        cmd_coverage()
