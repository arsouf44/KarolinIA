"""Dépôt de fichiers par le commanditaire : PDF fournis à la main (Persée, Academia, éditeurs…).

Le commanditaire déclare détenir les autorisations des auteurs (2026-12-06). Les plateformes qui
refusent les agents d'IA restent accessibles aux personnes : un PDF téléchargé par le commanditaire
et déposé ici est ingéré tel quel, avec sa provenance.

Identification, dans l'ordre :
  1. Persée : identifiant `<revue>_<issn>_<année>_num_…` dans le nom du fichier ou dans la page de
     garde (« persee.fr/doc/… ») → notice de la bibliographie Karolin si elle existe, sinon nouvelle
     publication `pub:persee:<id>` (titre et auteur pris dans la page de garde « Citer ce document »).
     Pagination imprimée : page de garde = feuillet 1, puis début imprimé (« pp. 81-97 »), contrôlée
     par le nombre de pages ;
  2. liste prioritaire du commanditaire (research/bibliography/seeds_commanditaire.json) : titre
     retrouvé dans la première page (recouvrement des mots ≥ 0,8) ;
  3. sinon publication `pub:depot:<sha12>`, titre à confirmer (premières lignes du PDF).
Le PDF n'est jamais versionné (data/literature/ est gitignoré) ; seul le registre l'est.

Un document Word (.docx) déposé est lu paragraphe par paragraphe (une seule « page », sans
pagination imprimée) ; il reçoit `pub:depot:<sha12>` et un titre à confirmer, sauf métadonnées
relevées dans `depot_overrides.json`. Une entrée d'override peut aussi fixer `ocr_langs` (langues
Tesseract) quand le document n'est pas dans les langues par défaut.

Usage : python -m karolin.sources.deposit <fichier.pdf|fichier.docx|dossier> [...]
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from karolin.sources.hal import extract_pages
from karolin.sources.ia_volumes import fold

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "research" / "bibliography"
LIT = ROOT / "data" / "literature" / "depot"
PERSEE = re.compile(r"\b([a-z]+_[0-9]{4}-[0-9x]{4}_\d{4}_[a-z]+_[0-9a-z_]+?)(?:\.pdf)?\b", re.I)
RIGHTS = {"C": "oui", "S": "oui (copie privée, non redistribuée)",
          "E": "oui (fichier déposé par le commanditaire ; autorisations des auteurs déclarées le 2026-12-06)",
          "R": "non", "basis": "dépôt du commanditaire"}


def overlap(title: str, text: str) -> float:
    A = {w for w in re.findall(r"[a-z0-9]+", fold(title)) if len(w) > 2}
    B = set(re.findall(r"[a-z0-9]+", fold(text)))
    return len(A & B) / len(A) if A else 0.0


def pdfinfo(p: Path) -> dict:
    r = subprocess.run(["pdfinfo", str(p)], capture_output=True, text=True, timeout=60)
    return {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in r.stdout.splitlines() if ":" in l)}


def identify(path: Path, pages: list[str], info: dict) -> dict:
    head = "\n".join(pages[:2])
    m = PERSEE.search(path.name) or re.search(r"persee\.fr/doc/([a-z]+_[0-9]{4}-[0-9x]{4}_[0-9a-z_]+)", head, re.I)
    if m:
        doc = m.group(1)
        pub_id, known = f"pub:persee:{doc}", False
        pm = BIB / "persee_metadata.jsonl"
        if pm.exists():
            for l in pm.open(encoding="utf-8"):
                r = json.loads(l)
                if r["doc_id"] == doc:
                    pub_id, known = r["pub_id"], True
                    break
        cit = re.search(r"Citer ce document / Cite this document :\s*(.+?)(?:doi :|https://www\.persee)", head, re.S)
        cit = re.sub(r"\s+", " ", cit.group(1)).strip() if cit else ""
        pp = re.search(r"pp?\.\s*(\d+)\s*-?\s*(\d+)?", cit)
        labels = [None] * len(pages)
        if pp:
            g1, g2 = pp.group(1), pp.group(2)
            if g2 is None and len(g1) >= 4 and len(g1) % 2 == 0:     # « pp. 306309 » (tiret perdu)
                g1, g2 = g1[:len(g1) // 2], g1[len(g1) // 2:]
            start, end = int(g1), (int(g2) if g2 else None)
            if end is not None and end < start:                        # « pp. 1234-56 » → 1234-1256
                end = int(g1[:len(g1) - len(g2)] + g2)
            if end is None or end - start + 2 == len(pages):
                labels = [None] + [str(start + i) for i in range(len(pages) - 1)]
        return {"pub_id": pub_id, "known": known, "doc_id": doc, "how": "identifiant Persée", "labels": labels,
                "publication": None if known else {"title": info.get("Title") or cit[:200], "authors": info.get("Author"),
                                                   "year": (re.search(r"_(\d{4})_", doc) or [None, None])[1],
                                                   "venue": "Persée (dépôt du commanditaire)", "url": f"https://www.persee.fr/doc/{doc}",
                                                   "category": "article", "citation": cit}}
    seeds = BIB / "seeds_commanditaire.json"
    if seeds.exists():
        best = max(((overlap(s["title"], head[:3000]), s) for s in json.loads(seeds.read_text())["items"]), key=lambda x: x[0])
        if best[0] >= 0.8:
            s = best[1]
            return {"pub_id": s["id"], "known": False, "how": f"liste du commanditaire (recouvrement {best[0]:.2f})",
                    "labels": [None] * len(pages),
                    "publication": {k: s.get(k) for k in ("title", "authors", "year", "url")} | {"category": "liste du commanditaire"}}
    first = " ".join(l.strip() for l in head.splitlines() if l.strip())[:200]
    ia = re.search(r"_IA_([A-Za-z0-9_.-]+?)(?:_\d+)?\.pdf$", path.name)
    if len(info.get("Title") or "") > 10:
        pub = {"title": info["Title"], "authors": info.get("Author"), "category": "dépôt",
               "title_status": "déclaré par les métadonnées internes du PDF"}
        if ia:
            pub |= {"url": f"https://archive.org/details/{ia.group(1)}", "venue": "Internet Archive"}
        return {"pub_id": None, "known": False, "how": "métadonnées internes du PDF (titre, auteur)",
                "labels": [None] * len(pages), "publication": pub}
    return {"pub_id": None, "known": False, "how": "non identifié (titre à confirmer)", "labels": [None] * len(pages),
            "publication": {"title": info.get("Title") or first, "authors": info.get("Author"), "category": "dépôt",
                            "title_status": "à confirmer"}}


def legible(pages: list[str]) -> float:
    """Part des caractères alphabétiques latins usuels : < 0,6 = encodage de police cassé."""
    t = "".join(pages)
    t = re.sub(r"\s+", "", t)
    if not t:
        return 0.0
    ok = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ0-9.,;:'’«»()\-]", t))
    return ok / len(t)


def _ocr_one(pdf: Path, i: int, d: str, langs: str) -> str:
    import os
    base = Path(d) / f"p{i}"
    subprocess.run(["pdftoppm", "-r", "300", "-gray", "-f", str(i), "-l", str(i), "-png", str(pdf), str(base)],
                   check=True, timeout=300)
    img = next(Path(d).glob(f"p{i}-*.png"), None) or next(Path(d).glob(f"p{i}.png"))
    env = dict(os.environ, OMP_THREAD_LIMIT="1")          # un fil par page : pas de surabonnement
    r = subprocess.run(["tesseract", str(img), "-", "-l", langs, "--psm", "1"], capture_output=True, text=True,
                       timeout=900, env=env)
    img.unlink()
    return r.stdout


def ocr_pages(pdf: Path, langs: str = "fra+eng+deu+lat+ita", workers: int | None = None) -> list[str]:
    """OCR (pdftoppm 300 dpi → tesseract), plusieurs pages en parallèle, quand la couche texte manque ou
    est illisible. L'ordre des pages est conservé."""
    import os
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    n = int(pdfinfo(pdf).get("Pages", "0"))
    workers = workers or max(1, (os.cpu_count() or 2))
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda i: _ocr_one(pdf, i, d, langs), range(1, n + 1)))


def docx_paragraphs(data: bytes) -> list[str]:
    """Texte d'un .docx (paragraphes de word/document.xml), sans exécuter quoi que ce soit."""
    import html
    import io
    import zipfile
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        p = re.sub(r"<w:tab/>", "\t", p)
        t = "".join(re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", p, re.S))
        if t.strip():
            paras.append(html.unescape(t).strip())
    return paras


def ingest_docx(path: Path, data: bytes) -> dict:
    sha = hashlib.sha256(data).hexdigest()
    doc_id = sha[:16]
    LIT.mkdir(parents=True, exist_ok=True)
    src = LIT / f"{doc_id}.docx"
    if not src.exists():
        shutil.copyfile(path, src)
    text = "\n\n".join(docx_paragraphs(data))
    ov_p = BIB / "depot_overrides.json"
    ov = json.loads(ov_p.read_text()).get(doc_id) if ov_p.exists() else None
    pub = {"title": re.sub(r"\.docx$", "", re.sub(r"^[0-9a-f]{8}-", "", path.name)), "authors": None,
           "category": "dépôt", "title_status": "à confirmer (nom du fichier déposé)"}
    how = "non identifié (titre à confirmer : nom du fichier)"
    if ov and ov.get("publication"):
        pub |= ov["publication"]
        how = f"relevé dans le document ({ov.get('evidence', '')})"
    with (LIT / f"{doc_id}.pages.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"page": 1, "label": None, "text": text}, ensure_ascii=False) + "\n")
    return {"pub_id": f"pub:depot:{doc_id}", "doc_id": doc_id, "sha256": sha, "pages": 1, "chars": len(text),
            "rights": RIGHTS, "identification": how,
            "provenance": {"deposited_by": "commanditaire", "date": datetime.date.today().isoformat(),
                           "original_name": re.sub(r"^[0-9a-f]{8}-", "", path.name)},
            "status": "texte extrait" if text.strip() else "vide", "printed_pages": False,
            "text_layer": "document Word (paragraphes)", "legibility": round(legible([text]), 3), "publication": pub}


def ingest(path: Path) -> dict:
    data = path.read_bytes()
    if path.suffix.lower() == ".docx" and data.startswith(b"PK"):
        return ingest_docx(path, data)
    if not data.startswith(b"%PDF"):
        return {"file": path.name, "status": "refusé (ni PDF ni .docx)"}
    sha = hashlib.sha256(data).hexdigest()
    LIT.mkdir(parents=True, exist_ok=True)
    pdf = LIT / f"{sha[:16]}.pdf"
    if not pdf.exists():
        shutil.copyfile(path, pdf)
    pages = extract_pages(pdf)
    ov_p = BIB / "depot_overrides.json"
    ov = json.loads(ov_p.read_text()).get(sha[:16]) if ov_p.exists() else None
    text_layer = "couche texte du PDF"
    leg = legible(pages)
    sparse = sum(len(t) for t in pages) < max(500, 100 * len(pages))
    if leg < 0.6 or sparse:
        if shutil.which("tesseract"):
            langs = (ov or {}).get("ocr_langs", "fra+eng+deu+lat+ita")
            pages = ocr_pages(pdf, langs)
            text_layer = f"OCR Tesseract {langs} (couche d'origine {'illisible' if leg < 0.6 else 'insuffisante'}, lisibilité {leg:.2f})"
        else:
            text_layer = f"couche illisible ou insuffisante (lisibilité {leg:.2f}) : OCR requis, Tesseract absent"
    doc_id = sha[:16]
    if ov and ov.get("char_map"):            # police mal encodée, table relevée dans le document (preuve citée)
        table = str.maketrans(ov["char_map"])
        pages = [t.translate(table) for t in pages]
        text_layer += f" ; caractères rétablis ({', '.join(f'{k}→{v}' for k, v in ov['char_map'].items())})"
    ident = identify(path, pages, pdfinfo(pdf))
    if ov and (ov.get("publication") or ov.get("label_offset") is not None):                                   # métadonnées relevées dans le PDF lui-même, avec preuve
        ident["publication"] = (ident.get("publication") or {}) | ov.get("publication", {})
        ident["how"] = f"relevé dans le PDF ({ov.get('evidence', '')})"
        if ov.get("label_offset") is not None:
            ident["labels"] = [str(i + ov["label_offset"]) if i >= ov.get("label_from", 1) else None
                               for i in range(1, len(pages) + 1)]
    with (LIT / f"{doc_id}.pages.jsonl").open("w", encoding="utf-8") as f:
        for i, (t, lab) in enumerate(zip(pages, ident["labels"]), 1):
            f.write(json.dumps({"page": i, "label": lab, "text": t}, ensure_ascii=False) + "\n")
    chars = sum(len(t) for t in pages)
    rec = {"pub_id": ident["pub_id"] or f"pub:depot:{doc_id}", "doc_id": doc_id, "sha256": sha, "pages": len(pages),
           "chars": chars, "rights": RIGHTS, "identification": ident["how"],
           "provenance": {"deposited_by": "commanditaire", "date": datetime.date.today().isoformat(), "original_name": re.sub(r"^[0-9a-f]{8}-", "", path.name)},
           "status": "texte extrait" if chars >= max(500, 100 * len(pages)) else "acquis (couche texte absente ou insuffisante : OCR requis)",
           "printed_pages": bool(any(ident["labels"])), "text_layer": text_layer, "legibility": round(legible(pages), 3)}
    if text_layer.startswith("couche illisible"):
        rec["status"] = "acquis (couche texte illisible : OCR requis)"
    if ident.get("publication"):
        rec["publication"] = ident["publication"]
    return rec


def main(argv=None) -> None:
    args = argv or sys.argv[1:]
    files = []
    for a in args:
        p = Path(a)
        files += sorted(list(p.rglob("*.pdf")) + list(p.rglob("*.docx"))) if p.is_dir() else [p]
    cov = BIB / "coverage_depot.jsonl"
    done = {}
    if cov.exists():
        for l in cov.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["sha256"]] = r
    for f in files:
        rec = ingest(f)
        if "sha256" in rec:
            prev = done.get(rec["sha256"])
            if prev and prev.get("provenance"):          # ré-ingestion : la provenance d'origine est gardée
                rec["provenance"] = prev["provenance"]
            done[rec["sha256"]] = rec
        print(json.dumps({k: rec.get(k) for k in ("provenance", "pub_id", "identification", "pages", "chars", "status", "printed_pages")},
                         ensure_ascii=False))
    with cov.open("w", encoding="utf-8") as fh:
        for r in done.values():
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
