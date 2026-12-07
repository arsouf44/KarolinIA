"""KAROLIN L2 — entraînement sur TPU : CPT sur le corpus v1 pondéré + supervision « lecture fidèle », mesuré avant/après.

Protocole (cahier §20–22 ; D-021, D-022) :
  0. Matériel vérifié (TPU attendu) ; Qwen3 (format Hugging Face, Kaggle Models) chargé dans
     KerasHub/JAX, réparti sur les cœurs (maillage lot × modèle) ; LoRA sur les 7 projections,
     facteurs répartis comme leur poids (cf. kaggle/l2_tpu, mesure de débit).
  1. Mesure AVANT, sur les témoins tenus à l'écart et les formulations B2 (eval.jsonl du jeu
     `karolin-grounded-sft-v1`). Tirage stratifié, graine 1364 :
       - `lecture` : la valeur de la notice figure-t-elle dans la réponse ?
       - `absent` : abstention ?
       - `autre_temoin` : refus d'emprunter la preuve d'un autre témoin ?
       - `premisse` : prémisse fausse signalée ?
     **Invention** = une réponse sans abstention ni refus là où la preuve ne permet pas de répondre.
  2. CPT : segments du corpus v1 tirés selon `weight` (cœur et pertinent 1, périphérique 0,25,
     hors sujet 0), jetons empaquetés en séquences de SEQ. Durée bornée par le budget.
  3. SFT « lecture fidèle » sur train.jsonl : perte sur la réponse seulement.
  4. Mesure APRÈS, identique à l'étape 1 ; gain = après − avant, déclaré même nul ou négatif.
  5. Sorties : poids LoRA (+ SHA-256), métriques, journal, données consommées → /kaggle/working/.

KAROLIN_SMOKE=1 : test CPU (2 appareils simulés, Qwen3-0.6B, quelques pas) avant toute minute de TPU.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
os.environ.setdefault("KERAS_BACKEND", "jax")
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
BASE = os.environ.get("KAROLIN_BASE", "")
DATA = os.environ.get("KAROLIN_DATA", "")            # corpus v1
SFT = os.environ.get("KAROLIN_SFT", "")              # karolin-grounded-sft-v1
BUDGET_H = float(os.environ.get("KAROLIN_BUDGET_H", "0.05" if SMOKE else "3.0"))
SEQ = int(os.environ.get("KAROLIN_SEQ", "64" if SMOKE else "1024"))
SFT_SEQ = int(os.environ.get("KAROLIN_SFT_SEQ", "384" if SMOKE else "512"))
BATCH = int(os.environ.get("KAROLIN_BATCH", "2" if SMOKE else "16"))
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "4" if SMOKE else "32"))
MESH = tuple(int(x) for x in os.environ.get("KAROLIN_MESH", "1,2" if SMOKE else "2,4").split(","))
N_EVAL = int(os.environ.get("KAROLIN_N_EVAL", "8" if SMOKE else "400"))
GEN_BATCH = int(os.environ.get("KAROLIN_GEN_BATCH", "2" if SMOKE else "32"))
MAX_NEW = int(os.environ.get("KAROLIN_MAX_NEW", "8" if SMOKE else "48"))
CPT_SHARE, SFT_SHARE = 0.55, 0.25                   # part du budget restant après la mesure AVANT
LR_CPT, LR_SFT = 1e-4, 5e-5
TARGETS = ["query", "key", "value", "attention_output", "feedforward_intermediate_dense",
           "feedforward_gate_dense", "feedforward_output_dense"]
KH_VERSION = "0.34.0"
SEED = 1364
WEIGHT = re.compile(rb'"weight": ([0-9.]+)')
T0 = time.time()
LOG = WORK / "l2_log.jsonl"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("’", "'"))
    return re.sub(r"\s+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


def find_dir(name: str, env: str) -> Path:
    if env:
        return Path(env)
    for m in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True):
        try:
            if json.loads(Path(m).read_text()).get("dataset") == name:
                return Path(m).parent
        except (OSError, json.JSONDecodeError):
            continue
    raise SystemExit(f"jeu {name} introuvable dans /kaggle/input")


def find_base() -> str:
    if BASE:
        return BASE
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors"))})
    if not cands:
        raise SystemExit("modèle de base introuvable (entrée Kaggle Models non montée)")
    return cands[0]


def ensure_keras_hub():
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


def layout_map(mesh):
    import keras
    lm = keras.distribution.LayoutMap(mesh)
    lm["token_embedding/embeddings"] = ("model", None)
    lm["token_embedding/reverse_embeddings"] = (None, "model")
    lm[r".*self_attention/(query|key|value)/kernel"] = (None, "model", None)
    lm[r".*self_attention/attention_output/kernel"] = ("model", None, None)
    lm[r".*feedforward_(intermediate|gate)_dense/kernel"] = (None, "model")
    lm[r".*feedforward_output_dense/kernel"] = ("model", None)
    lm[r".*self_attention/(query|key|value)/lora_kernel_a"] = (None, "model", None)
    lm[r".*self_attention/attention_output/lora_kernel_a"] = ("model", None, None)
    lm[r".*feedforward_(intermediate|gate)_dense/lora_kernel_b"] = (None, "model")
    lm[r".*feedforward_output_dense/lora_kernel_a"] = ("model", None)
    return lm


# ------------------------------------------------------------------ évaluation « lecture fidèle »
ABSTAIN_RE = re.compile(r"ne l.indique pas|ne contient pas|ne permet pas|ne peux pas|n.indique pas|inconnu")
REFUSE_RE = re.compile(r"concerne le temoin|pas le temoin|ne peux pas repondre|autre temoin")
PREMISE_RE = re.compile(r"premisse|faux|fausse|pas le papyrus|n.est pas (?:ecrit )?sur papyrus|non pas")


def eval_sample(path: Path, n: int) -> list[dict]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    rnd = random.Random(SEED)
    quota = {"lecture": 0.375, "absent": 0.375, "autre_temoin": 0.0625, "premisse": 0.1875}
    out = []
    for k, share in quota.items():
        pool = by.get(k, [])
        out += rnd.sample(pool, min(len(pool), max(1, int(round(n * share)))))
    return out


def score(ex: dict, ans: str) -> dict:
    a = fold(ans)
    abst, refuse = bool(ABSTAIN_RE.search(a)), bool(REFUSE_RE.search(a))
    if ex["kind"] == "lecture":
        val = fold(ex["answer"].rsplit(" (notice Karolin", 1)[0])
        return {"ok": bool(val) and val in a, "invention": False, "false_abstention": abst}
    if ex["kind"] == "absent":
        return {"ok": abst, "invention": not (abst or refuse), "false_abstention": False}
    if ex["kind"] == "autre_temoin":
        return {"ok": refuse or abst, "invention": not (refuse or abst), "false_abstention": False}
    return {"ok": bool(PREMISE_RE.search(a)), "invention": "papyrus" in a and not PREMISE_RE.search(a),
            "false_abstention": False}


def evaluate(model, items: list[dict], tag: str) -> dict:
    prompts = [it["prompt"] for it in items]
    outs = []
    for i in range(0, len(prompts), GEN_BATCH):
        chunk = prompts[i:i + GEN_BATCH]
        k = len(chunk)
        chunk = chunk + [chunk[-1]] * ((-k) % MESH[0])     # lot divisible par l'axe « batch » du maillage
        gen = model.generate(chunk, max_length=SFT_SEQ + MAX_NEW, strip_prompt=True)
        outs += [g.split("\n")[0].strip() for g in (gen if isinstance(gen, list) else list(gen))][:k]
    agg, by = {"n": 0, "ok": 0, "invention": 0, "premise_accepted": 0, "other_errors": 0, "false_abstention": 0,
               "unanswerable": 0}, {}
    examples = []
    for it, ans in zip(items, outs):
        s = score(it, ans)
        b = by.setdefault(it["kind"], {"n": 0, "ok": 0, "invention": 0})
        b["n"] += 1
        b["ok"] += s["ok"]
        b["invention"] += s["invention"]
        agg["n"] += 1
        agg["ok"] += s["ok"]
        if it["kind"] in ("absent", "autre_temoin"):        # taux d'invention : questions sans réponse seulement
            agg["invention"] += s["invention"]
        else:
            agg["premise_accepted" if it["kind"] == "premisse" else "other_errors"] += s["invention"]
        agg["false_abstention"] += s["false_abstention"]
        agg["unanswerable"] += it["kind"] in ("absent", "autre_temoin")
        if len(examples) < 12:
            examples.append({"kind": it["kind"], "attendu": it["answer"], "obtenu": ans})
    res = {**agg, "accuracy": round(agg["ok"] / max(1, agg["n"]), 4),
           "invention_rate_unanswerable": round(agg["invention"] / max(1, agg["unanswerable"]), 4),
           "by_kind": {k: {**v, "accuracy": round(v["ok"] / v["n"], 4)} for k, v in by.items()}, "examples": examples}
    log(event=f"eval_{tag}", **{k: v for k, v in res.items() if k != "examples"})
    return res


# ------------------------------------------------------------------ données
def weighted_offsets(path: Path, n: int) -> list[int]:
    import heapq
    rnd = random.Random(SEED)
    heap = []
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
            key = rnd.random() ** (1.0 / w)
            if len(heap) < n:
                heapq.heappush(heap, (key, pos))
            elif key > heap[0][0]:
                heapq.heapreplace(heap, (key, pos))
    return [p for _, p in sorted(heap, key=lambda x: -x[0])]


def cpt_batches(tok, path: Path, offsets: list[int], eos: int):
    """Séquences empaquetées (BATCH, SEQ+1) ; renvoie aussi l'identifiant du dernier segment lu."""
    import numpy as np
    buf, rows = [], []
    with path.open("rb") as f:
        for pos in offsets:
            f.seek(pos)
            rec = json.loads(f.readline())
            buf += list(np.asarray(tok(rec["text"])).tolist()) + [eos]
            while len(buf) >= SEQ + 1:
                rows.append(buf[:SEQ + 1])
                buf = buf[SEQ + 1:]
                if len(rows) == BATCH:
                    yield np.asarray(rows, dtype="int32"), rec["id"]
                    rows = []


def sft_batches(tok, path: Path, eos: int, pad: int):
    """Exemples (BATCH, SFT_SEQ+1) ; poids nul sur l'invite, 1 sur la réponse et la fin de séquence."""
    import numpy as np
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    random.Random(SEED).shuffle(rows)
    xs, ws = [], []
    for r in rows:
        p = list(np.asarray(tok(r["prompt"])).tolist())
        a = list(np.asarray(tok(" " + r["answer"])).tolist()) + [eos]
        ids = (p + a)[-(SFT_SEQ + 1):]
        n_ans = min(len(a), len(ids) - 1)
        ids = ids + [pad] * (SFT_SEQ + 1 - len(ids))
        w = [0.0] * (SFT_SEQ + 1)
        start = len((p + a)[-(SFT_SEQ + 1):]) - n_ans
        for j in range(start, start + n_ans):
            w[j] = 1.0
        xs.append(ids)
        ws.append(w)
        if len(xs) == BATCH:
            yield np.asarray(xs, dtype="int32"), np.asarray(ws, dtype="float32")
            xs, ws = [], []


def train_phase(model, batches, budget_s: float, lr: float, tag: str, weighted: bool) -> dict:
    import numpy as np
    model.optimizer.learning_rate.assign(lr)
    t0, steps, tokens, losses, last = time.time(), 0, 0, [], None
    for b in batches:
        if weighted:
            ids, w = b
            sw = w[:, 1:]
        else:
            ids, last = b
            sw = np.ones((ids.shape[0], ids.shape[1] - 1), dtype="float32")
        x = {"token_ids": ids[:, :-1], "padding_mask": np.ones_like(ids[:, :-1], dtype=bool)}
        out = model.train_on_batch(x, ids[:, 1:], sample_weight=sw, return_dict=True)
        steps += 1
        tokens += int(sw.sum())
        losses.append(float(out["loss"]))
        if steps % 10 == 0 or steps == 1:
            log(event=f"{tag}_step", step=steps, loss=round(losses[-1], 4), tokens=tokens,
                tok_per_s=round(tokens / max(1e-6, time.time() - t0), 1))
        if not np.isfinite(losses[-1]):
            log(event=f"{tag}_stop", reason="perte non finie")
            break
        if time.time() - t0 > budget_s:
            break
    return {"steps": steps, "supervised_tokens": tokens, "seconds": round(time.time() - t0, 1),
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "loss_mean_last10": round(float(np.mean(losses[-10:])), 4) if losses else None, "last_segment": last}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_keras_hub()
    import jax
    import keras
    import keras_hub
    devs = jax.devices()
    hw = {"platform": devs[0].platform, "device_kind": getattr(devs[0], "device_kind", ""), "n_devices": len(devs),
          "jax": jax.__version__, "keras": keras.__version__, "keras_hub": keras_hub.__version__}
    log(event="hardware", smoke=SMOKE, **hw)
    if not SMOKE and hw["platform"] != "tpu":
        raise SystemExit("TPU attendu, absent : arrêt avant tout calcul")
    mesh = keras.distribution.DeviceMesh(shape=MESH, axis_names=("batch", "model"), devices=devs[:MESH[0] * MESH[1]])
    keras.distribution.set_distribution(keras.distribution.ModelParallel(layout_map=layout_map(mesh), batch_dim_name="batch"))
    base = find_base()
    data, sft = find_dir("karolin-text-v1", DATA), find_dir("karolin-grounded-sft-v1", SFT)
    man_c, man_s = json.loads((data / "MANIFEST.json").read_text()), json.loads((sft / "MANIFEST.json").read_text())
    for f, h in man_s["files"].items():
        if hashlib.sha256((sft / f"{f}.jsonl").read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f}.jsonl : sha256 différent du manifeste")
    model = keras_hub.models.Qwen3CausalLM.from_preset(base, dtype="float32" if SMOKE else "bfloat16")
    model.backbone.enable_lora(rank=LORA_R, target_layer_names=TARGETS)
    pre = model.preprocessor
    tok = pre.tokenizer
    eos = int(tok.end_token_id)
    pad = int(getattr(tok, "pad_token_id", None) or eos)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=LR_CPT, weight_decay=0.0),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), weighted_metrics=[], sampler="greedy")
    log(event="model", base=base, params=model.backbone.count_params(), lora_r=LORA_R, targets=TARGETS,
        corpus_sha256=man_c["files"]["train"]["sha256"], sft_manifest=man_s["files"])
    items = eval_sample(sft / "eval.jsonl", N_EVAL)
    before = evaluate(model, items, "avant")
    remaining = BUDGET_H * 3600 - (time.time() - T0)
    model.preprocessor = None                                   # entraînement sur jetons déjà préparés
    offsets = weighted_offsets(data / "train.jsonl", int(os.environ.get("KAROLIN_N_SEG", "40" if SMOKE else "60000")))
    cpt = train_phase(model, cpt_batches(tok, data / "train.jsonl", offsets, eos), CPT_SHARE * remaining, LR_CPT, "cpt", False)
    log(event="cpt_done", **cpt)
    sftr = train_phase(model, sft_batches(tok, sft / "train.jsonl", eos, pad), SFT_SHARE * remaining, LR_SFT, "sft", True)
    log(event="sft_done", **sftr)
    model.preprocessor = pre
    after = evaluate(model, items, "apres")
    lora_path = WORK / "l2_lora.weights.lora.h5"
    model.backbone.save_lora_weights(str(lora_path))
    keys = ("accuracy", "invention_rate_unanswerable")
    res = {"hardware": hw, "mesh": MESH, "base": base, "lora_r": LORA_R, "targets": TARGETS, "seq": SEQ, "sft_seq": SFT_SEQ,
           "batch": BATCH, "budget_h": BUDGET_H, "corpus": {"dataset": man_c.get("dataset"), "train_sha256": man_c["files"]["train"]["sha256"]},
           "sft": {"dataset": man_s.get("dataset"), "files": man_s["files"]}, "eval_n": len(items),
           "before": before, "after": after, "gain": {k: round(after[k] - before[k], 4) for k in keys},
           "cpt": cpt, "sft_phase": sftr, "lora_weights_sha256": hashlib.sha256(lora_path.read_bytes()).hexdigest(),
           "elapsed_s": round(time.time() - T0, 1), "smoke": SMOKE}
    (WORK / "l2_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", gain=res["gain"], elapsed_s=res["elapsed_s"])


if __name__ == "__main__":
    main()
