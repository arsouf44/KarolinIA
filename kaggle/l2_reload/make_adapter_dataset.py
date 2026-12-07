"""Construit le jeu privé `karolin-l2-adapter-v1` à partir des sorties du noyau karolin-l2-train.

Contenu : poids LoRA KerasHub (l2_lora.weights.lora.h5), résultats TPU (l2_results.json), le code exact
d'entraînement (l2_train.py, pour le tirage et la notation), le convertisseur (l2_export.py) et la version de
service int8 (int8.py, LoRA fusionné, poids int8 : modèle de ≈ 9 Go pour machine de 15 Go), avec
ADAPTER_MANIFEST.json (SHA-256 de chaque fichier). Contrôle : l'empreinte des poids égale celle consignée
par le noyau TPU (lora_weights_sha256).

Usage : python kaggle/l2_reload/make_adapter_dataset.py SORTIES_L2/ JEU/ [--base Qwen/Qwen3-8B] [--id arsenegomez/...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(l2_out: Path, dest: Path, base: str = "Qwen/Qwen3-8B", ds_id: str = "arsenegomez/karolin-l2-adapter-v1") -> dict:
    res = json.loads((l2_out / "l2_results.json").read_text())
    lora = l2_out / "l2_lora.weights.lora.h5"
    sha = hashlib.sha256(lora.read_bytes()).hexdigest()
    if sha != res["lora_weights_sha256"]:
        raise SystemExit(f"poids LoRA : sha256 {sha[:12]}… différent de celui du noyau TPU {res['lora_weights_sha256'][:12]}…")
    dest.mkdir(parents=True, exist_ok=True)
    for src in (lora, l2_out / "l2_results.json", ROOT / "kaggle" / "l2_train" / "l2_train.py",
                ROOT / "src" / "karolin" / "training" / "l2_export.py", ROOT / "src" / "karolin" / "inference" / "int8.py"):
        shutil.copy2(src, dest / src.name)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())
             if p.name not in ("ADAPTER_MANIFEST.json", "dataset-metadata.json")}
    man = {"dataset": "karolin-l2-adapter-v1", "base": base, "lora_file": lora.name, "files": files,
           "entrainement": {k: res.get(k) for k in ("hardware", "lora_r", "budget_h", "elapsed_s", "gain")},
           "licence_base": "Apache-2.0 (Qwen3)", "usage": "kaggle/l2_reload ; karolin.training.l2_export ; karolin.inference.int8"}
    (dest / "ADAPTER_MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    (dest / "dataset-metadata.json").write_text(json.dumps(
        {"title": "karolin-l2-adapter-v1", "id": ds_id, "licenses": [{"name": "other"}]}, indent=1) + "\n")
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("l2_out")
    ap.add_argument("dest")
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--id", default="arsenegomez/karolin-l2-adapter-v1")
    a = ap.parse_args()
    print(json.dumps(build(Path(a.l2_out), Path(a.dest), a.base, a.id), ensure_ascii=False, indent=1))
