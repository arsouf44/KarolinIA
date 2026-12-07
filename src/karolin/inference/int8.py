"""Servir L2 sur une machine modeste : LoRA fusionné à la volée, poids en int8, PyTorch seul (CPU).

Qwen3-8B en bf16 occupe 16,4 Go : il ne tient pas dans une machine de 15 Go (conteneur Claude Code, Kaggle
CPU de faible mémoire). Ce module fabrique, sans paquet natif supplémentaire, un point de contrôle de
≈ 9 Go qui y tient :

- le LoRA de L2 (`l2_lora.weights.lora.h5`, KerasHub) est converti par `karolin.training.l2_export` puis
  **ajouté aux poids** (W + B·A, échelle 1) projection par projection, sans charger le modèle entier ;
- chaque projection linéaire (q, k, v, o, gate, up, down, et `lm_head` s'il n'est pas lié aux plongements)
  est quantifiée en int8 **par ligne** (symétrique, échelle bf16 ; on divise par l'échelle déjà arrondie en
  bf16, si bien que la seule erreur est l'arrondi int8) ; plongements et normes restent en bf16 ;
- au chargement, ces projections deviennent des `Int8Linear` calculés par `aten._weight_int8pack_mm`
  (int8 × bf16, noyau CPU de PyTorch) : les activations ne sont pas quantifiées, d'où une perte faible,
  mesurée par `compare` (logits et réponses gloutonnes) avant tout usage.

Usage :
  python -m karolin.inference.int8 build BASE_DIR OUT_DIR [--lora l2_lora.weights.lora.h5]
  python -m karolin.inference.int8 compare BASE_DIR OUT_DIR [--lora …]   # écart au modèle bf16 (+ LoRA)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

LINEAR = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json",
                   "special_tokens_map.json", "added_tokens.json")
SHARD_BYTES = 2 * 1024 ** 3


def quantize_rows(w):
    """int8 symétrique par ligne ; renvoie (q int8, échelles bf16) avec q·échelle ≈ w."""
    import torch
    w = w.float()
    s = (w.abs().amax(dim=1).clamp(min=1e-8) / 127.0).to(torch.bfloat16)
    q = torch.round(w / s.float()[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


def lora_deltas(lora_path: Path, config: dict) -> dict:
    """{nom du poids transformers: (B, A)} depuis le fichier KerasHub (échelle alpha/r = 1, cf. l2_export)."""
    import torch
    try:
        from karolin.training.l2_export import read_lora, to_peft
    except ImportError:                     # noyau Kaggle : l2_export.py chargé depuis le jeu de l'adaptateur
        from l2_export import read_lora, to_peft
    lora, rank = read_lora(Path(lora_path))
    tensors, _ = to_peft(lora, rank, config)
    out = {}
    for k, v in tensors.items():
        if k.endswith(".lora_A.weight"):
            name = k[len("base_model.model."):-len(".lora_A.weight")] + ".weight"
            out[name] = (torch.from_numpy(tensors[k[:-len("lora_A.weight")] + "lora_B.weight"]), torch.from_numpy(v))
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(base_dir: str, out_dir: str, lora_path: str | None = None, shard_source=None) -> dict:
    """Écrit OUT_DIR : poids int8 (+ LoRA fusionné), config, tokeniseur, QUANT_MANIFEST.json.

    `shard_source` : itérable de fragments safetensors téléchargés un à un (`hf_shards`) ; chacun est
    effacé après conversion, si bien que le disque n'a jamais à contenir le modèle bf16 entier."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    base, out = Path(base_dir), Path(out_dir)
    cfg = json.loads((base / "config.json").read_text())
    tied = bool(cfg.get("tie_word_embeddings", False))
    deltas = lora_deltas(Path(lora_path), cfg) if lora_path else {}
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("model-*.safetensors"):
        old.unlink()
    shard, size, n_shard, index, used = {}, 0, 0, {}, set()
    stats = {"int8": 0, "bf16": 0, "lora_fusionnes": 0}

    def flush():
        nonlocal shard, size, n_shard
        if shard:
            name = f"model-{n_shard:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "pt"})
            index.update({k: name for k in shard})
            n_shard += 1
            shard, size = {}, 0

    def process(f: Path):
        nonlocal size
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                t = st.get_tensor(k)
                quant = bool(LINEAR.match(k)) or (k == "lm_head.weight" and not tied)
                if quant:
                    w = t.float()
                    if k in deltas:
                        b, a = deltas[k]
                        w += b @ a
                        used.add(k)
                        stats["lora_fusionnes"] += 1
                    q, s = quantize_rows(w)
                    shard[k], shard[k[:-len("weight")] + "scales"] = q, s
                    size += q.numel() + 2 * s.numel()
                    stats["int8"] += 1
                else:
                    shard[k] = t.to(torch.bfloat16).contiguous() if t.is_floating_point() else t.contiguous()
                    size += shard[k].numel() * shard[k].element_size()
                    stats["bf16"] += 1
                if size >= SHARD_BYTES:
                    flush()

    for f in (shard_source() if shard_source else sorted(base.glob("*.safetensors"))):
        process(Path(f))
        if shard_source:                      # fragment téléchargé : effacé dès qu'il est converti
            Path(f).unlink()
    flush()
    missing = sorted(set(deltas) - used)
    if missing:
        raise ValueError(f"{len(missing)} poids LoRA sans poids de base correspondant, ex. {missing[:3]}")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    shutil.copy(base / "config.json", out / "config.json")
    for name in TOKENIZER_FILES:
        if (base / name).exists():
            shutil.copy(base / name, out / name)
    man = {"methode": "int8 symétrique par ligne (échelle bf16), poids seuls ; activations bf16 ; "
                      "noyau aten._weight_int8pack_mm",
           "base": str(base), "base_config_sha256": _sha256(base / "config.json"), "lie_aux_plongements": tied,
           "lora": ({"fichier": Path(lora_path).name, "sha256": _sha256(Path(lora_path)), "echelle": 1.0}
                    if lora_path else None),
           "comptes": stats,
           "fichiers": {p.name: _sha256(p) for p in sorted(out.glob("model-*.safetensors"))},
           "octets": sum(p.stat().st_size for p in out.glob("model-*.safetensors")),
           "module": "karolin.inference.int8"}
    (out / "QUANT_MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    return man


def hf_shards(repo: str, base_dir: str, token: str | None = None):
    """Prépare BASE_DIR (config, tokeniseur) et rend les fragments du dépôt Hugging Face un par un."""
    from huggingface_hub import hf_hub_download
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    for name in ("config.json",) + TOKENIZER_FILES + ("model.safetensors.index.json",):
        try:
            hf_hub_download(repo, name, local_dir=base, token=token)
        except Exception:                       # fichier facultatif absent du dépôt
            if name == "config.json":
                raise
    idx = base / "model.safetensors.index.json"
    names = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]

    def gen():
        for n in names:
            yield hf_hub_download(repo, n, local_dir=base, token=token)
    return gen


def _int8_linear_cls():
    import torch

    class Int8Linear(torch.nn.Module):
        """Projection à poids int8 par ligne ; activations en bf16."""

        def __init__(self, in_features: int, out_features: int):
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device="meta"))
            self.register_buffer("scales", torch.empty(out_features, dtype=torch.bfloat16, device="meta"))

        def forward(self, x):
            shape = x.shape
            y = torch.ops.aten._weight_int8pack_mm(x.reshape(-1, shape[-1]).to(torch.bfloat16), self.weight, self.scales)
            return y.reshape(*shape[:-1], self.out_features).to(x.dtype)

    return Int8Linear


def load(qdir: str, threads: int | None = None, verify_files: bool = False):
    """Modèle transformers prêt pour `generate`, poids int8 ; renvoie (modèle, tokeniseur)."""
    import os
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    q = Path(qdir)
    man = json.loads((q / "QUANT_MANIFEST.json").read_text())
    if verify_files:
        for name, h in man["fichiers"].items():
            if _sha256(q / name) != h:
                raise SystemExit(f"{name} : empreinte différente du manifeste")
    torch.set_num_threads(threads or os.cpu_count() or 4)
    cfg = AutoConfig.from_pretrained(q)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    Int8Linear = _int8_linear_cls()
    index = json.loads((q / "model.safetensors.index.json").read_text())["weight_map"]
    quant_mods = {k[:-len(".scales")] for k in index if k.endswith(".scales")}
    for name in quant_mods:
        parent, _, child = name.rpartition(".")
        mod = model.get_submodule(parent) if parent else model
        old = getattr(mod, child)
        setattr(mod, child, Int8Linear(old.in_features, old.out_features))
    sd = {}
    for p in sorted(q.glob("model-*.safetensors")):
        # copie en mémoire propre : les tenseurs projetés depuis le fichier (mmap, décalage aligné sur 8 octets)
        # font planter le noyau int8 sur Qwen3-8B (vu le 2026-12-07) ; la copie les aligne
        sd.update({k: v.clone() for k, v in load_file(str(p)).items()})
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if unexpected:
        raise ValueError(f"clés inattendues : {unexpected[:5]}")
    if man["lie_aux_plongements"]:
        model.lm_head.weight = model.model.embed_tokens.weight
        missing = [m for m in missing if m != "lm_head.weight"]
    if missing:
        raise ValueError(f"clés manquantes : {missing[:5]}")
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.device.type == "meta":
            raise ValueError(f"tenseur resté sur l'appareil meta : {n}")
    model.eval()
    tok = AutoTokenizer.from_pretrained(q)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def compare(base_dir: str, qdir: str, lora_path: str | None = None, texts: list[str] | None = None) -> dict:
    """Écart du modèle int8 au modèle bf16 de référence (transformers, + même LoRA ajouté en bf16)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    texts = texts or ["Notice Karolin du témoin K-1-7-2 (source : karolin_site)\nDate : 30 janvier 1417\nLieu : Paris",
                      "In nomine sanctae et individuae Trinitatis. Hludowicus divina ordinante providentia imperator augustus."]
    tok = AutoTokenizer.from_pretrained(base_dir)
    ref = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16).eval()
    if lora_path:
        cfg = json.loads((Path(base_dir) / "config.json").read_text())
        with torch.no_grad():
            for k, (b, a) in lora_deltas(Path(lora_path), cfg).items():
                p = ref.get_parameter(k)
                p.copy_((p.float() + b @ a).to(p.dtype))
    t0 = time.time()
    model, _ = load(qdir)
    load_s = time.time() - t0
    rows = []
    with torch.inference_mode():
        for text in texts:
            ids = tok(text, return_tensors="pt")["input_ids"]
            a = ref(ids).logits.float()[0]
            b = model(ids).logits.float()[0]
            rel = ((a - b).norm(dim=-1) / a.norm(dim=-1)).max().item()
            rows.append({"jetons": ids.shape[1], "ecart_relatif_max": round(rel, 5),
                         "top1_identiques": int((a.argmax(-1) == b.argmax(-1)).sum()), "positions": ids.shape[1]})
    return {"chargement_s": round(load_s, 1), "textes": rows}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["build", "compare"])
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--lora")
    ap.add_argument("--hf-repo", help="télécharger la base fragment par fragment depuis ce dépôt (BASE = dossier de travail)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        import os
        src = hf_shards(a.hf_repo, a.base, os.environ.get("HF_TOKEN")) if a.hf_repo else None
        print(json.dumps(build(a.base, a.out, a.lora, src), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(compare(a.base, a.out, a.lora), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
