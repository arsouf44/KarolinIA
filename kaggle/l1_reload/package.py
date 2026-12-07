"""Assemble le jeu privé `karolin-l1-adapter-v1` (adaptateur L1, module l1_text.py, résultats GPU, empreintes).

Usage : python kaggle/l1_reload/package.py --adapter models/l1_text_qlora_v1/l1_adapter \
            --results models/l1_text_qlora_v1/l1_results.json --out data/kaggle_inputs/karolin-l1-adapter-v1
Le dossier produit n'est jamais versionné (data/ est exclu du dépôt public).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = ("adapter_config.json", "adapter_model.safetensors", "README.md")   # le tokeniseur vient du modèle de base


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset-id", default="arsenegomez/karolin-l1-adapter-v1")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in KEEP:                                   # à plat : l'envoi Kaggle ignore les sous-dossiers
        shutil.copy(Path(a.adapter) / f, out / f)
    shutil.copy(ROOT / "kaggle" / "l1_text" / "l1_text.py", out / "l1_text.py")
    shutil.copy(a.results, out / "l1_results.json")
    files = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name not in ("ADAPTER_MANIFEST.json", "dataset-metadata.json")}
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    man = {"dataset": a.dataset_id.split("/")[-1], "git_commit": head,
           "source": "sortie du noyau arsenegomez/karolin-l1-text-qlora v1 (2026-12-07)", "files": files}
    (out / "ADAPTER_MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": a.dataset_id.split("/")[-1], "id": a.dataset_id, "isPrivate": True, "licenses": [{"name": "other"}],
         "subtitle": "Adaptateur LoRA KAROLIN L1 (Qwen3-8B) et empreintes"}, ensure_ascii=False, indent=1))
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
