"""Rendre L2 utilisable hors du noyau d'entraînement : poids LoRA KerasHub → adaptateur PEFT (transformers).

`kaggle/l2_train` enregistre les facteurs LoRA de KerasHub (`l2_lora.weights.lora.h5`, `save_lora_weights`).
Ce module les convertit, sans KerasHub, en un adaptateur PEFT exact pour Qwen3 dans `transformers`, et peut
fusionner l'adaptateur dans le modèle de base pour le service (vLLM, llama.cpp, etc.).

Correspondance (vérifiée par égalité des sorties, `kaggle/l2_reload` et test CPU sur Qwen3-0.6B) :
- KerasHub range les noyaux comme `transformers` transposés puis remis en forme : `q/k/v` (hidden, têtes, dim_tête),
  `o` (têtes, dim_tête, hidden), MLP (entrée, sortie) ; ordre des têtes h·D + d identique.
- Keras applique LoRA à un `EinsumDense` par `noyau + (alpha/r) · A @ B`, A de forme `noyau[:-1] + (r,)`, B (r, dernier).
  Pour `o_proj` et le MLP, c'est un LoRA ordinaire de rang r. Pour `q/k/v`, A porte un axe « tête » : la mise à
  jour est un LoRA de rang têtes × r (B bloc-diagonal, le même B pour chaque tête). PEFT le représente
  exactement avec `rank_pattern` ; l'échelle alpha/r = 1 de Keras est reproduite par `alpha_pattern`.
- Les entrées du fichier sont numérotées par la position de la couche parmi les couches à poids du modèle ;
  pour Qwen3 : index = 3 + 13·couche + {down 0, gate 1, up 2, o 5, v 6, k 8, q 10} (relevé sur KerasHub 0.34 avec
  28 et 36 couches, contrôlé par les formes à chaque conversion).

Usage : python -m karolin.training.l2_export LORA.h5 CONFIG.json SORTIE/ [--base Qwen/Qwen3-8B]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

OFFSET = {"down_proj": 0, "gate_proj": 1, "up_proj": 2, "o_proj": 5, "v_proj": 6, "k_proj": 8, "q_proj": 10}
PREFIX = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
          "up_proj": "mlp", "gate_proj": "mlp", "down_proj": "mlp"}


def lora_index(layer: int, module: str) -> int:
    return 3 + 13 * layer + OFFSET[module]


def read_lora(path: Path) -> tuple[dict, int]:
    """{index: (A, B)} en float32, et le rang."""
    import h5py
    import numpy as np
    out = {}
    with h5py.File(path, "r") as f:
        for k in f["lora"].keys():
            if k.isdigit():
                v = f[f"lora/{k}/vars"]
                out[int(k)] = (np.asarray(v["lora_kernel_a"], dtype=np.float32), np.asarray(v["lora_kernel_b"], dtype=np.float32))
    ranks = {b.shape[0] for _, b in out.values()}
    if len(ranks) != 1:
        raise ValueError(f"rangs multiples dans {path} : {ranks}")
    return out, ranks.pop()


def to_peft(lora: dict, rank: int, cfg: dict) -> tuple[dict, dict]:
    """Tenseurs PEFT {nom: tableau} et rangs par module, depuis les facteurs Keras."""
    import numpy as np
    L, H, KV = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    D, hid, inter = cfg["head_dim"], cfg["hidden_size"], cfg["intermediate_size"]
    expected = {"q_proj": ((hid, H, rank), (rank, D)), "k_proj": ((hid, KV, rank), (rank, D)),
                "v_proj": ((hid, KV, rank), (rank, D)), "o_proj": ((H, D, rank), (rank, hid)),
                "up_proj": ((hid, rank), (rank, inter)), "gate_proj": ((hid, rank), (rank, inter)),
                "down_proj": ((inter, rank), (rank, hid))}
    if len(lora) != 7 * L:
        raise ValueError(f"{len(lora)} couches LoRA pour {7 * L} attendues ({L} couches × 7 projections)")
    tensors, ranks = {}, {}
    for layer in range(L):
        for mod, (sa, sb) in expected.items():
            a, b = lora[lora_index(layer, mod)]
            if a.shape != sa or b.shape != sb:
                raise ValueError(f"couche {layer} {mod} : formes {a.shape} {b.shape}, attendues {sa} {sb}")
            if mod in ("q_proj", "k_proj", "v_proj"):
                heads = a.shape[1]
                A = a.transpose(1, 2, 0).reshape(heads * rank, hid)          # ligne h·r + k
                B = np.zeros((heads * D, heads * rank), dtype=np.float32)    # bloc-diagonal
                for h in range(heads):
                    B[h * D:(h + 1) * D, h * rank:(h + 1) * rank] = b.T
                ranks[mod] = heads * rank
            elif mod == "o_proj":
                A = a.reshape(H * D, rank).T
                B = b.T
                ranks[mod] = rank
            else:
                A, B = a.T, b.T
                ranks[mod] = rank
            base = f"base_model.model.model.layers.{layer}.{PREFIX[mod]}.{mod}"
            tensors[f"{base}.lora_A.weight"] = np.ascontiguousarray(A)
            tensors[f"{base}.lora_B.weight"] = np.ascontiguousarray(B)
    return tensors, ranks


def export(lora_path: Path, config_path: Path, out_dir: Path, base_name: str = "Qwen/Qwen3-8B") -> dict:
    from safetensors.numpy import save_file
    cfg = json.loads(Path(config_path).read_text())
    lora, rank = read_lora(Path(lora_path))
    tensors, ranks = to_peft(lora, rank, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    pattern = {m: r for m, r in ranks.items() if r != rank}
    adapter_cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_name,
                   "r": rank, "lora_alpha": rank, "rank_pattern": pattern, "alpha_pattern": dict(pattern),
                   "target_modules": sorted(OFFSET), "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
                   "use_rslora": False, "use_dora": False, "init_lora_weights": True, "inference_mode": True,
                   "modules_to_save": None}
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=1) + "\n")
    man = {"source": str(Path(lora_path).name),
           "source_sha256": hashlib.sha256(Path(lora_path).read_bytes()).hexdigest(),
           "base": base_name, "rang_keras": rank, "rangs_peft": ranks, "echelle": 1.0,
           "fichiers": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out_dir.iterdir())
                        if p.name != "EXPORT_MANIFEST.json"},
           "convertisseur": "karolin.training.l2_export"}
    (out_dir / "EXPORT_MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return man


def merge(base_dir: str, adapter_dir: Path, out_dir: Path, dtype: str = "bfloat16") -> Path:
    """Fusionne l'adaptateur dans le modèle de base (pour le service) ; écrit un modèle transformers complet."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=getattr(torch, dtype))
    model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lora")
    ap.add_argument("config", help="config.json du modèle de base transformers")
    ap.add_argument("out")
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--merge-into", help="dossier du modèle de base : écrire aussi le modèle fusionné dans OUT/merged")
    a = ap.parse_args(argv)
    man = export(Path(a.lora), Path(a.config), Path(a.out), a.base)
    print(json.dumps(man, indent=1, ensure_ascii=False))
    if a.merge_into:
        print("fusionné :", merge(a.merge_into, Path(a.out), Path(a.out) / "merged"))


if __name__ == "__main__":
    main()
