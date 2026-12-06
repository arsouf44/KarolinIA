"""Internet Archive : ouvrages anciens cités par la bibliographie Karolin (éditions, inventaires).

archive.org autorise l'accès automatisé (robots.txt : seules /control/ et /report/ sont exclues)
et expose une API de métadonnées. Tout PDF librement téléchargeable est acquis (les droits
d'entraînement reposent, hors domaine public et licences ouvertes, sur les autorisations des
auteurs déclarées par le commanditaire le 2026-12-06). Les documents en prêt contrôlé
(« borrow », accès restreint) ne sont jamais contournés.

Texte : couche OCR du PDF d'accès (pdftotext, une page PDF = un feuillet numérisé) ; la
pagination imprimée vient de `<id>_page_numbers.json` quand le nombre de pages concorde
(champ `label`), sinon elle est laissée vide plutôt que devinée.

Usage : python -m karolin.sources.internet_archive
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import time
import urllib.parse
from pathlib import Path

from karolin.sources.hal import extract_pages
from karolin.sources.readonly_http import get_json, request

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "ia"
ITEM = re.compile(r"archive\.org/details/([A-Za-z0-9_.-]+)")


def item_id(url: str) -> str | None:
    m = ITEM.search(url or "")
    return m.group(1) if m else None


def _year(m: dict) -> int | None:
    ys = [int(y) for y in re.findall(r"\b(1[4-9]\d\d|20\d\d)\b", str(m.get("date") or m.get("year") or ""))]
    return min(ys) if ys else None


def rights_for(m: dict | None) -> dict:
    if not m:
        return {"C": "?", "S": "?", "E": "?", "R": "?", "basis": "métadonnées introuvables"}
    lic = (m.get("licenseurl") or "").lower()
    status = m.get("possible-copyright-status") or ""
    y = _year(m)
    if "creativecommons.org" in lic or "publicdomain" in lic:
        return {"C": "oui", "S": "oui", "E": "oui (licence ouverte)", "R": "oui (selon licence)", "basis": lic}
    if status == "NOT_IN_COPYRIGHT" or (y is not None and y < 1900):
        return {"C": "oui", "S": "oui", "E": "oui (domaine public)", "R": "oui (domaine public)",
                "basis": f"possible-copyright-status={status or '—'} ; date={m.get('date')}"}
    return {"C": "oui", "S": "oui (copie privée, non redistribuée)",
            "E": "oui (autorisations signées des auteurs déclarées par le commanditaire le 2026-12-06)", "R": "non",
            "basis": f"statut de droit d'auteur non établi (possible-copyright-status={status or '—'}, date={m.get('date')})"}


def pick_pdf(files: dict, ident: str) -> str | None:
    """PDF d'accès avec couche texte : <id>.pdf, sinon « Text PDF » / « Additional Text PDF »."""
    if f"{ident}.pdf" in files:
        return f"{ident}.pdf"
    for fmt in ("Text PDF", "Additional Text PDF"):
        for n, f in files.items():
            if f.get("format") == fmt:
                return n
    return None


def main(max_mb: int = 400) -> None:
    con = sqlite3.connect(DB)
    pubs = [(pid, url) for pid, url in con.execute("SELECT id, url FROM publication") if item_id(url or "")]
    LIT.mkdir(parents=True, exist_ok=True)
    BIB.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with (BIB / "coverage_ia.jsonl").open("w", encoding="utf-8") as fc, \
         (BIB / "ia_metadata.jsonl").open("w", encoding="utf-8") as fm:
        for pid, url in pubs:
            ident = item_id(url)
            try:
                d = get_json(f"https://archive.org/metadata/{ident}", timeout=60)
            except Exception as e:
                d = {"error": str(e)[:200]}
            m = d.get("metadata")
            rights = rights_for(m)
            files = {f["name"]: f for f in d.get("files", [])}
            fm.write(json.dumps({"pub_id": pid, "doc_id": ident, "url": url,
                                 "meta": {k: (m or {}).get(k) for k in ("title", "date", "creator", "language",
                                          "licenseurl", "possible-copyright-status", "imagecount")}},
                                ensure_ascii=False, sort_keys=True) + "\n")
            rec = {"pub_id": pid, "doc_id": ident, "url": url, "rights": rights, "sha256": None, "pages": None}
            pdf_name = pick_pdf(files, ident)
            pages_out = LIT / f"{ident}.pages.jsonl"
            if not m:
                rec["status"] = "inaccessible (métadonnées introuvables)"
            elif not rights["E"].startswith("oui"):
                rec["status"] = "localisé (droits non établis : non acquis)"
            elif not pdf_name:
                rec["status"] = "localisé (pas de PDF d'accès)"
            elif int(files[pdf_name].get("size", 0)) > max_mb * 2**20:
                rec["status"] = "localisé (PDF trop volumineux)"
            else:
                pdf = LIT / f"{ident}.pdf"
                if not pdf.exists():
                    status, _, body = request(f"https://archive.org/download/{ident}/{urllib.parse.quote(pdf_name)}",
                                              timeout=600)
                    if status != 200 or not body.startswith(b"%PDF"):
                        rec["status"] = f"inaccessible (HTTP {status})"
                    else:
                        pdf.write_bytes(body)
                    time.sleep(1.0)
                if pdf.exists():
                    rec["sha256"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
                    if not pages_out.exists():
                        pages = extract_pages(pdf)
                        labels = [None] * len(pages)
                        pn = next((n for n in files if n.endswith("_page_numbers.json")), None)
                        if pn:
                            st, _, b = request(f"https://archive.org/download/{ident}/{urllib.parse.quote(pn)}",
                                               timeout=120)
                            if st == 200:
                                pl = json.loads(b).get("pages", [])
                                if len(pl) == len(pages):
                                    labels = [p.get("pageNumber") or None for p in pl]
                        with pages_out.open("w", encoding="utf-8") as f:
                            for i, (t, lab) in enumerate(zip(pages, labels), 1):
                                f.write(json.dumps({"page": i, "label": lab, "text": t}, ensure_ascii=False) + "\n")
                    rows = [json.loads(l) for l in pages_out.open(encoding="utf-8")]
                    chars = sum(len(r["text"]) for r in rows)
                    rec.update(pages=len(rows), chars=chars,
                               labels=sum(1 for r in rows if r.get("label")),
                               status="texte extrait" if chars >= max(500, 100 * len(rows)) else "acquis (couche texte absente ou insuffisante : OCR requis)")
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            fc.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"); fc.flush()
            print(ident, rec["status"], rec.get("pages") or "", file=sys.stderr)
            time.sleep(0.3)
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
