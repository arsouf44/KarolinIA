"""Manifeste vérifiable du corpus d'images Karolin.

Joint le catalogue (instantané du site) et l'inventaire R2 (lecture seule) :
  data/manifests/images.jsonl     une ligne par image cataloguée
  data/manifests/orphans.jsonl    objets R2 absents du catalogue
  data/manifests/MANIFEST_SUMMARY.json

Identifiants stables :
  act_id   = identifiant Karolin de la pièce (ex. K-1-7-1) — témoin documentaire
  image_id = <chemin f sans 'images/'> (ex. K-1-7-1/recto, signatures/clotaire2-k-1-7-1)
L'empreinte d'intégrité est l'ETag R2 (MD5 du contenu si l'objet n'a pas été
téléversé en plusieurs parties ; sinon marqué 'multipart', MD5 à calculer au flux).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

R2_PUBLIC = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"

# Sources dont les droits imposent une restriction (voir registers/RIGHTS.md)
RESTRICTED_CREDIT_MARKERS = ("kornbluth",)


def load_catalog(snapshot_dir: Path):
    d = json.loads((snapshot_dir / "json" / "actes.json").read_text())
    return d["META"], d["ACTS_RAW"]


def rights_class(act: dict, im: dict) -> str:
    blob = " ".join(str(x) for x in [im.get("cr", ""), im.get("src", ""), im.get("cap", ""),
                                      act.get("phl", "")]).lower()
    if any(m in blob for m in RESTRICTED_CREDIT_MARKERS):
        return "restricted_photographer_copyright"
    return "published_by_karolin"  # à préciser source par source (RIGHTS.md)


def build(snapshot_dir: Path, r2_jsonl: Path, outdir: Path) -> dict:
    meta, acts = load_catalog(snapshot_dir)
    r2 = {}
    for line in r2_jsonl.open():
        o = json.loads(line)
        r2[o["key"]] = o
    used = set()
    rows = []
    anomalies = collections.Counter()
    for a in acts:
        recto = next((m for m in a.get("im", []) if m.get("v") == "recto"), None)
        for idx, m in enumerate(a.get("im", [])):
            f = m["f"]
            image_id = f[len("images/"):] if f.startswith("images/") else f
            files = {}
            for ext in ("jpg", "png"):
                k = f"{f}.{ext}"
                if k in r2:
                    o = r2[k]
                    used.add(k)
                    et = o["etag"] or ""
                    files[ext] = {"r2_key": k, "bytes": o["size"],
                                  "md5": None if "-" in et else et,
                                  "etag": et, "last_modified": o["last_modified"]}
            if not files:
                anomalies["catalog_image_missing_in_r2"] += 1
            exp_png = m.get("pb")
            if exp_png and "png" in files and files["png"]["bytes"] != exp_png:
                anomalies["png_size_mismatch_catalog_vs_r2"] += 1
            if m.get("b") and "jpg" in files and files["jpg"]["bytes"] != m["b"]:
                anomalies["jpg_size_mismatch_catalog_vs_r2"] += 1
            master = "jpg" if "jpg" in files else ("png" if "png" in files else None)  # D-003 : PNG = décodage du JPEG
            row = {
                "image_id": image_id,
                "act_id": a["id"],
                "order": idx,
                "view": m.get("v"),
                "width": m.get("w"), "height": m.get("h"),
                "master_format": master,
                "files": files,
                "source_cliche": m.get("s") or None,
                "credit": m.get("cr"),
                "caption": m.get("cap"),
                "mark_kind": m.get("mk"),
                "crop_box_in_parent": m.get("box"),
                "crop_parent_presumed": (recto["f"][len("images/"):] if (m.get("box") and recto) else None),
                "transcription": m.get("tr"),
                "translation_note": m.get("trn"),
                "person_key": m.get("kk"),
                "rights_class": rights_class(a, m),
                "acquisition_status": "available_r2" if files else "missing",
                "read_status": "not_read",
            }
            rows.append(row)
    orphans = [r2[k] for k in r2 if k not in used]
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "images.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (outdir / "orphans.jsonl").open("w") as f:
        for o in orphans:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    tot_master = sum(r["files"][r["master_format"]]["bytes"] for r in {x["image_id"]: x for x in rows}.values() if r["master_format"])
    summary = {
        "catalog_snapshot": str(snapshot_dir),
        "catalog_version": meta,
        "acts_in_catalog": len(acts),
        "acts_with_images": sum(1 for a in acts if a.get("im")),
        "image_appearances_in_catalog": len(rows),
        "unique_photographs": len({r["image_id"] for r in rows}),
        "images_available_r2": sum(1 for r in rows if r["files"]),
        "master_bytes_jpeg_or_png_only": tot_master,
        "megapixels_total": round(sum((r["width"] or 0) * (r["height"] or 0) for r in rows) / 1e6, 1),
        "views": collections.Counter(r["view"] for r in rows).most_common(),
        "rights_classes": collections.Counter(r["rights_class"] for r in rows).most_common(),
        "md5_known": sum(1 for r in rows for x in r["files"].values() if x["md5"]),
        "r2_objects_total": len(r2),
        "r2_orphans": len(orphans),
        "r2_orphans_bytes": sum(o["size"] for o in orphans),
        "r2_orphan_examples": [o["key"] for o in orphans[:25]],
        "anomalies": dict(anomalies),
    }
    (outdir / "MANIFEST_SUMMARY.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data/sources/karolin_site/2026-12-06")
    ap.add_argument("--r2", default="data/manifests/r2_objects.jsonl")
    ap.add_argument("--out", default="data/manifests")
    a = ap.parse_args(argv)
    s = build(Path(a.snapshot), Path(a.r2), Path(a.out))
    print(json.dumps(s, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
