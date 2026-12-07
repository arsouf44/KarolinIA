"""KAROLIN L2-TPU — mesure de débit et pas d'entraînement réels de Qwen3 + LoRA sur TPU (continuation §10, §20).

Pourquoi : L1 a mesuré 161 jetons/s sur un T4. Une passe sur le corpus représente ≈ 290 h de T4, hors
de portée du quota GPU (6 h/semaine). Le quota TPU (20 h/semaine) n'a jamais été mesuré. Ce noyau
mesure, sur le matériel réel :
  1. le chargement de Qwen3 (format Hugging Face monté depuis Kaggle Models) dans KerasHub/JAX,
     **réparti** sur les cœurs TPU (maillage lot × modèle, table de répartition publiée ci-dessous) ;
  2. LoRA sur toutes les projections (attention et MLP) ;
  3. des pas d'entraînement sur le **corpus v1 pondéré** (segments tirés selon `weight` : cœur et
     pertinent 1, périphérique 0,25, hors sujet 0), séquences de SEQ jetons ;
  4. le débit en jetons/s hors compilation, le temps de compilation, et la perte du premier et du
     dernier pas. La perte doit baisser ; sinon c'est déclaré.
Sortie : /kaggle/working/l2_tpu_results.json et, si KAROLIN_SAVE=1, les poids LoRA.

KAROLIN_SMOKE=1 : test CPU avec 8 appareils simulés (XLA_FLAGS=--xla_force_host_platform_device_count=8),
Qwen3-0.6B, quelques pas. Il valide le code et la répartition avant toute minute de TPU.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import time
from pathlib import Path

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
os.environ.setdefault("KERAS_BACKEND", "jax")
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
BASE = os.environ.get("KAROLIN_BASE", "")
DATA = os.environ.get("KAROLIN_DATA", "")
SEQ = int(os.environ.get("KAROLIN_SEQ", "128" if SMOKE else "1024"))
BATCH = int(os.environ.get("KAROLIN_BATCH", "4" if SMOKE else "16"))         # lot global (réparti sur l'axe « batch »)
STEPS = int(os.environ.get("KAROLIN_STEPS", "3" if SMOKE else "40"))
WARMUP = int(os.environ.get("KAROLIN_WARMUP", "1" if SMOKE else "3"))        # pas exclus du chronométrage
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "4" if SMOKE else "32"))
MESH = tuple(int(x) for x in os.environ.get("KAROLIN_MESH", "2,4").split(","))   # (lot, modèle)
LR = float(os.environ.get("KAROLIN_LR", "1e-4"))
# mêmes projections que L1 (attention et MLP) ; KerasHub ne met LoRA que sur query/value par défaut
TARGETS = os.environ.get("KAROLIN_LORA_TARGETS", "query,key,value,attention_output,feedforward_intermediate_dense,"
                         "feedforward_gate_dense,feedforward_output_dense").split(",")
KH_VERSION = "0.34.0"
N_SEG = int(os.environ.get("KAROLIN_N_SEG", "200" if SMOKE else "20000"))
SEED = 1364
WEIGHT = __import__("re").compile(rb'"weight": ([0-9.]+)')
T0 = time.time()
LOG = WORK / "l2_tpu_log.jsonl"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def find_base() -> str:
    if BASE:
        return BASE
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors"))})
    if not cands:
        raise SystemExit("modèle de base introuvable (entrée Kaggle Models non montée)")
    return cands[0]


def find_data() -> Path:
    if DATA:
        return Path(DATA)
    for m in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True):
        try:
            if json.loads(Path(m).read_text()).get("dataset") == "karolin-text-v1":
                return Path(m).parent
        except (OSError, json.JSONDecodeError):
            continue
    raise SystemExit("jeu karolin-text-v1 introuvable dans /kaggle/input")


def layout_map(mesh):
    """Répartition des poids Qwen3 (noms KerasHub) sur l'axe « model » ; les petits poids sont répliqués.
    Têtes d'attention, dimension cachée du MLP et vocabulaire sont coupés, jamais la dimension du modèle
    portée par les normes."""
    import keras
    lm = keras.distribution.LayoutMap(mesh)
    lm["token_embedding/embeddings"] = ("model", None)
    lm["token_embedding/reverse_embeddings"] = (None, "model")
    lm[r".*self_attention/(query|key|value)/kernel"] = (None, "model", None)
    lm[r".*self_attention/attention_output/kernel"] = ("model", None, None)
    lm[r".*feedforward_(intermediate|gate)_dense/kernel"] = (None, "model")
    lm[r".*feedforward_output_dense/kernel"] = ("model", None)
    # LoRA : chaque facteur suit la coupe de son poids, sinon la correction A·B serait calculée en entier
    # sur chaque cœur (une copie du modèle par cœur ; mémoire saturée dès le test sur 8 appareils simulés)
    lm[r".*self_attention/(query|key|value)/lora_kernel_a"] = (None, "model", None)
    lm[r".*self_attention/attention_output/lora_kernel_a"] = ("model", None, None)
    lm[r".*feedforward_(intermediate|gate)_dense/lora_kernel_b"] = (None, "model")
    lm[r".*feedforward_output_dense/lora_kernel_a"] = ("model", None)
    return lm


def weighted_segments(data: Path, n: int) -> list[str]:
    """Tirage pondéré (poids du corpus v1) sans remise, reproductible, sur train.jsonl."""
    import heapq
    rnd = random.Random(SEED)
    heap: list[tuple[float, int]] = []          # (clé, position dans le fichier) : n éléments au plus en mémoire
    path = data / "train.jsonl"
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            m = WEIGHT.search(line)
            w = float(m.group(1)) if m else 1.0
            if w <= 0:
                continue
            key = rnd.random() ** (1.0 / w)                                # clés d'Efraimidis–Spirakis
            if len(heap) < n:
                heapq.heappush(heap, (key, pos))
            elif key > heap[0][0]:
                heapq.heapreplace(heap, (key, pos))
    out = []
    with path.open("rb") as f:
        for _, pos in sorted(heap, key=lambda x: -x[0]):
            f.seek(pos)
            out.append(json.loads(f.readline())["text"])
    return out


def ensure_keras_hub():
    """L'image TPU de Kaggle peut précéder KerasHub 0.34 (Qwen3) : installation de cette version seule."""
    try:
        import keras_hub
        ok = tuple(int(x) for x in keras_hub.__version__.split(".")[:2]) >= (0, 34)
    except ImportError:
        ok = False
    if not ok:
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"keras-hub=={KH_VERSION}"], check=True)
        log(event="install", package=f"keras-hub=={KH_VERSION}")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_keras_hub()
    import jax
    import keras
    import keras_hub
    import numpy as np
    devs = jax.devices()
    hw = {"platform": devs[0].platform, "device_kind": getattr(devs[0], "device_kind", ""), "n_devices": len(devs),
          "jax": jax.__version__, "keras": keras.__version__, "keras_hub": keras_hub.__version__}
    log(event="hardware", smoke=SMOKE, **hw)
    if not SMOKE and hw["platform"] != "tpu":
        raise SystemExit("TPU attendu, absent : arrêt avant tout calcul")
    if MESH[0] * MESH[1] != len(devs):
        raise SystemExit(f"maillage {MESH} incompatible avec {len(devs)} appareils")
    mesh = keras.distribution.DeviceMesh(shape=MESH, axis_names=("batch", "model"), devices=devs)
    keras.distribution.set_distribution(keras.distribution.ModelParallel(layout_map=layout_map(mesh),
                                                                         batch_dim_name="batch"))
    base = find_base()
    t = time.time()
    model = keras_hub.models.Qwen3CausalLM.from_preset(base, dtype="float32" if SMOKE else "bfloat16")
    model.backbone.enable_lora(rank=LORA_R, target_layer_names=TARGETS)
    model.preprocessor.sequence_length = SEQ
    n_all = model.backbone.count_params()
    n_tr = sum(int(np.prod(v.shape)) for v in model.backbone.trainable_weights)
    shard = {v.path: str(getattr(v.value, "sharding", "")) for v in model.backbone.weights[:6]}
    log(event="model", base=base, params=n_all, trainable=n_tr, lora_r=LORA_R, lora_targets=TARGETS,
        seconds=round(time.time() - t, 1),
        sharding_examples=shard)
    data = find_data()
    man = json.loads((data / "MANIFEST.json").read_text())
    texts = weighted_segments(data, max(N_SEG, BATCH * (STEPS + WARMUP)))
    log(event="data", dataset=man.get("dataset"), train_sha256=man["files"]["train"]["sha256"], segments=len(texts),
        sampling="pondéré par weight (Efraimidis–Spirakis), graine 1364")
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=LR, weight_decay=0.0),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), weighted_metrics=[])
    x, y, sw = model.preprocessor(texts[:BATCH * (STEPS + WARMUP)])            # jetons, cibles décalées, masque
    x = {k: np.asarray(v) for k, v in x.items()}
    y, sw = np.asarray(y), np.asarray(sw)
    model.preprocessor = None                    # entrées déjà en jetons : ne pas retokeniser à chaque pas
    losses, times = [], []
    for s in range(STEPS + WARMUP):
        sl = slice(s * BATCH, (s + 1) * BATCH)
        t = time.time()
        out = model.train_on_batch({k: v[sl] for k, v in x.items()}, y[sl], sample_weight=sw[sl], return_dict=True)
        jax.block_until_ready(model.backbone.trainable_weights[0].value)
        dt = time.time() - t
        losses.append(float(out["loss"]))
        times.append(dt)
        log(event="step", step=s + 1, loss=round(losses[-1], 4), seconds=round(dt, 3), warmup=s < WARMUP)
    timed = times[WARMUP:]
    real_tokens = int(sw[BATCH * WARMUP:].sum())
    tok_s = (BATCH * SEQ * len(timed)) / sum(timed)
    res = {"hardware": hw, "mesh": {"batch": MESH[0], "model": MESH[1]}, "base": base, "params": n_all,
           "trainable": n_tr, "lora_r": LORA_R, "lora_targets": TARGETS, "seq": SEQ, "global_batch": BATCH, "steps_timed": len(timed),
           "compile_and_first_step_s": round(times[0], 1), "tokens_per_s": round(tok_s, 1),
           "non_padding_tokens_per_s": round(real_tokens / sum(timed), 1),
           "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
           "loss_decreased": losses[-1] < losses[0], "dataset_train_sha256": man["files"]["train"]["sha256"],
           "hours_for_100M_tokens": round(1e8 / tok_s / 3600, 1), "elapsed_s": round(time.time() - T0, 1)}
    if os.environ.get("KAROLIN_SAVE") == "1":
        model.backbone.save_lora_weights(str(WORK / "l2_lora.weights.lora.h5"))
        res["lora_weights_sha256"] = hashlib.sha256((WORK / "l2_lora.weights.lora.h5").read_bytes()).hexdigest()
    (WORK / "l2_tpu_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", tokens_per_s=res["tokens_per_s"], loss_first=res["loss_first"], loss_last=res["loss_last"])


if __name__ == "__main__":
    main()
