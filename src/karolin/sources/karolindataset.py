"""Ingestion du dépôt du commanditaire `arsouf44/karolindataset` (PDF de littérature + manifestes).

Le commanditaire a collecté ces PDF avec ses propres scripts (GitHub Actions, en-tête « Karolin
bibliographic import ») et les dépose pour le projet : ils suivent la voie du dépôt (D-012, D-013).
Chaque PDF est ingéré avec sa provenance complète : dépôt, commit, fichier, URL d'origine, licence
et preuve de licence telles que les manifestes les déclarent.

Identification (dans l'ordre) :
  1. identifiant OpenAlex du manifeste → `pub:oa:W…` (fusion avec les découvertes OpenAlex) ;
  2. identifiant HAL dans l'URL d'origine → notice Karolin correspondante (registre HAL) ;
  3. identifiant Persée dans l'URL → notice Karolin (persee_metadata) ;
  4. sinon `pub:kd:<sha16>` avec titre et auteurs du manifeste.
Texte : couche texte du PDF ; OCR Tesseract si elle est illisible ou insuffisante.

Sorties : data/literature/karolindataset/<sha16>.pages.jsonl (non versionné) ;
research/bibliography/coverage_karolindataset.jsonl (versionné).
Usage : python -m karolin.sources.karolindataset /chemin/vers/karolindataset [--workers 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from karolin.sources.deposit import legible, ocr_pages
from karolin.sources.hal import extract_pages

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "karolindataset"
REPO = "https://github.com/arsouf44/karolindataset"
DECL = "oui (dépôt du commanditaire ; autorisations des auteurs déclarées le 2026-12-06)"


def manifests(repo: Path) -> dict[str, dict]:
    """sha256 (ou nom de fichier) → métadonnées déclarées par les manifestes du dépôt."""
    meta: dict[str, dict] = {}
    for name in ("manifest.json", "preselected_import_manifest.json"):
        p = repo / "literature" / name
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            if r.get("file"):
                meta[Path(r["file"]).name] = r | {"_manifest": name}
                if r.get("sha256"):
                    meta[r["sha256"]] = r | {"_manifest": name}
    return meta


def lookup_tables() -> tuple[dict, dict]:
    hal, persee = {}, {}
    p = BIB / "coverage_hal.jsonl"
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if r.get("hal_id"):
                hal[r["hal_id"]] = r["pub_id"]
    p = BIB / "persee_metadata.jsonl"
    if p.exists():
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            persee[r["doc_id"]] = r["pub_id"]
    return hal, persee


def identify(m: dict, sha: str, hal: dict, persee: dict) -> tuple[str, str, dict | None]:
    url = " ".join(str(m.get(k) or "") for k in ("pdf_url", "final_url", "landing_url"))
    pub = {"title": m.get("title"), "authors": m.get("authors"), "year": str(m.get("year") or ""),
           "url": m.get("landing_url") or m.get("final_url") or m.get("pdf_url"), "category": "dépôt KAROLINDataset",
           "doi": m.get("doi")}
    oid = re.search(r"openalex\.org/(W\d+)", str(m.get("id") or ""))
    if oid:
        return f"pub:oa:{oid.group(1)}", "identifiant OpenAlex du manifeste", pub | {"openalex": m["id"]}
    h = re.search(r"\b((?:hal|halshs|tel|dumas)-\d{8})", url) or re.search(r"\b((?:hal|halshs|tel|dumas)-\d{8})", str(m.get("id") or ""))
    if h and h.group(1) in hal:
        return hal[h.group(1)], f"notice HAL de la bibliographie Karolin ({h.group(1)})", None
    d = re.search(r"persee\.fr/(?:doc|docAsPDF)/([a-z]+_[0-9]{4}-[0-9x]{4}_[0-9a-z_]+)", url, re.I)
    if d and d.group(1) in persee:
        return persee[d.group(1)], f"notice Persée de la bibliographie Karolin ({d.group(1)})", None
    return f"pub:kd:{sha[:16]}", "métadonnées du manifeste KAROLINDataset", pub


def text_of(pdf: Path) -> tuple[list[str], str, float]:
    pages = extract_pages(pdf)
    leg = legible(pages) if pages else 0.0
    sparse = sum(len(t) for t in pages) < max(500, 100 * max(1, len(pages)))
    if (leg < 0.6 or sparse) and shutil.which("tesseract"):
        pages = ocr_pages(pdf, workers=1)
        return pages, f"OCR Tesseract (couche d'origine {'illisible' if leg < 0.6 else 'insuffisante'}, lisibilité {leg:.2f})", legible(pages)
    return pages, "couche texte du PDF", leg


def ingest_one(args) -> dict:
    pdf, m, commit, hal, persee = args
    data = pdf.read_bytes()
    if not data.startswith(b"%PDF"):
        return {"file": pdf.name, "status": "refusé (pas un PDF)"}
    sha = hashlib.sha256(data).hexdigest()
    pub_id, how, pub = identify(m or {}, sha, hal, persee)
    doc_id = sha[:16]
    out = LIT / f"{doc_id}.pages.jsonl"
    try:
        pages, layer, leg = text_of(pdf)
    except Exception as e:
        return {"pub_id": pub_id, "doc_id": doc_id, "sha256": sha, "status": f"erreur d'extraction ({str(e)[:120]})"}
    with out.open("w", encoding="utf-8") as f:
        for i, t in enumerate(pages, 1):
            f.write(json.dumps({"page": i, "label": None, "text": t}, ensure_ascii=False) + "\n")
    chars = sum(len(t) for t in pages)
    lic = (m or {}).get("license") or ""
    rec = {"pub_id": pub_id, "doc_id": doc_id, "sha256": sha, "pages": len(pages), "chars": chars,
           "identification": how, "text_layer": layer, "legibility": round(leg, 3),
           "status": "texte extrait" if chars >= max(500, 100 * max(1, len(pages))) and leg >= 0.6
           else "acquis (texte insuffisant ou illisible après OCR)",
           "rights": {"C": "oui", "S": "oui (copie privée)", "E": DECL,
                      "R": f"selon licence déclarée ({lic})" if lic.startswith("cc") else "non",
                      "license_declared": lic or None, "license_evidence": (m or {}).get("license_evidence"),
                      "basis": "dépôt du commanditaire (KAROLINDataset)"},
           "provenance": {"repository": REPO, "commit": commit, "file": f"literature/pdf/{pdf.name}",
                          "source_url": (m or {}).get("final_url") or (m or {}).get("pdf_url"),
                          "manifest": (m or {}).get("_manifest"), "query": (m or {}).get("query")}}
    if pub:
        rec["publication"] = pub
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = manifests(repo)
    hal, persee = lookup_tables()
    LIT.mkdir(parents=True, exist_ok=True)
    pdfs = sorted((repo / "literature" / "pdf").glob("*.pdf"))
    jobs = [(p, meta.get(p.name) or meta.get(p.stem), commit, hal, persee) for p in pdfs]
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(ingest_one, jobs):
            recs.append(r)
            print(r.get("pub_id"), r.get("status"), r.get("pages"), r.get("identification", ""), file=sys.stderr)
    by = {}
    for r in recs:                    # un même PDF déposé deux fois : une seule entrée
        by[r.get("sha256") or r.get("file")] = r
    with (BIB / "coverage_karolindataset.jsonl").open("w", encoding="utf-8") as f:
        for r in by.values():
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    import collections
    print(json.dumps({"pdf": len(pdfs), "commit": commit,
                      "statuts": collections.Counter(r["status"] for r in by.values()),
                      "identification": collections.Counter(r.get("identification", "").split(" (")[0] for r in by.values())},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
