"""KAROLIN L2 v3 — entraînement sur TPU : CPT pondéré + supervision v3, mesuré avant/pendant/après, repris par points de contrôle.

Protocole (cahier §20–22, §25.2 ; D-021, D-022, D-026, audit du 2026-12-07) :
  0. Matériel vérifié (TPU attendu) ; Qwen3-8B post-entraîné (Kaggle Models `qwen-3/transformers/8b`,
     « Pretraining & Post-training ») dans KerasHub/JAX, réparti sur les cœurs (maillage lot × modèle) ; LoRA sur
     les 7 projections, facteurs répartis comme leur poids.
  1. **Gabarit de conversation Qwen3** (mode sans réflexion) à l'entraînement ET à l'évaluation :
     `<|im_start|>user\n{invite}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{réponse}<|im_end|>`
     — le modèle post-entraîné garde la forme qu'il connaît ; `karolin.inference.reader` emploie la même.
  2. Mesures AVANT : (a) questions tenues à l'écart, tirage stratifié par forme (graine 1364), notées selon
     `eval_rule` (exact, contient, abstention, JSON) ou, pour les formes v2, la notation v2 ; **invention** =
     réponse sans abstention là où la preuve ne permet pas de répondre ; (b) **perplexité de validation par palier
     de pertinence** (corpus v1, partition val) : mesure directe de l'effet du CPT.
  3. CPT : segments tirés selon `weight`, nettoyés (césures, espaces, segments courts ou illisibles écartés).
     Puis mesure MI-PARCOURS : perplexité par palier + sous-échantillon des questions (l'érosion éventuelle des
     capacités d'instruction par le CPT sur texte brut est ainsi mesurée, pas supposée).
  4. SFT sur train.jsonl (perte sur la réponse seulement), plusieurs passes si le budget le permet.
  5. Mesures APRÈS identiques ; gain = après − avant, déclaré même nul ou négatif.
  Optimisation : AdamW, **taux d'apprentissage avec montée linéaire puis décroissance en cosinus** (sur la durée
  de chaque phase, plancher 10 %) ; en cas de saturation mémoire, micro-lots **avec accumulation de gradients**
  (`gradient_accumulation_steps`) : la taille de lot effective reste BATCH.
  **Points de contrôle** toutes les KAROLIN_CKPT_MIN minutes et à chaque fin de phase (`ckpt/l2_lora.ckpt.lora.h5`
  + `ckpt/state.json`) : une session interrompue ne perd que l'intervalle courant ; une session suivante (autre
  noyau, sortie de celui-ci en entrée, ou KAROLIN_RESUME) reprend les poids et saute les données consommées
  (l'état de l'optimiseur n'est pas conservé : nouvelle montée du taux à la reprise, consigné).
  Sorties : poids LoRA (+ SHA-256), métriques, journal, données consommées → /kaggle/working/.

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
SFT = os.environ.get("KAROLIN_SFT", "")              # jeu de supervision (karolin-grounded-sft-v3 par défaut)
SFT_NAME = os.environ.get("KAROLIN_SFT_NAME", "karolin-grounded-sft-v3")
RESUME = os.environ.get("KAROLIN_RESUME", "")        # dossier ckpt/ d'une session précédente (sinon cherché en entrée)
BUDGET_H = float(os.environ.get("KAROLIN_BUDGET_H", "0.05" if SMOKE else "8.0"))
CKPT_MIN = float(os.environ.get("KAROLIN_CKPT_MIN", "0.3" if SMOKE else "30"))
SEQ = int(os.environ.get("KAROLIN_SEQ", "64" if SMOKE else "1024"))
SFT_SEQ = int(os.environ.get("KAROLIN_SFT_SEQ", "384" if SMOKE else "512"))
BATCH = int(os.environ.get("KAROLIN_BATCH", "2" if SMOKE else "16"))
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "4" if SMOKE else "32"))
MESH = tuple(int(x) for x in os.environ.get("KAROLIN_MESH", "1,2" if SMOKE else "2,4").split(","))
N_EVAL = int(os.environ.get("KAROLIN_N_EVAL", "8" if SMOKE else "400"))
GEN_BATCH = int(os.environ.get("KAROLIN_GEN_BATCH", "2" if SMOKE else "32"))
MAX_NEW = int(os.environ.get("KAROLIN_MAX_NEW", "8" if SMOKE else "120"))   # réponse la plus longue du jeu v2 : 113 jetons
CPT_SHARE, SFT_SHARE = 0.35, 0.45                   # part du budget restant après les mesures AVANT
LR_CPT, LR_SFT = 5e-5, 1e-4                         # crêtes ; CPT prudent sur un modèle post-entraîné
WARMUP = int(os.environ.get("KAROLIN_WARMUP", "2" if SMOKE else "30"))
LR_FLOOR = 0.1
N_MID = int(os.environ.get("KAROLIN_N_MID", "4" if SMOKE else "112"))     # questions de la mesure mi-parcours
N_PPL = int(os.environ.get("KAROLIN_N_PPL", "2" if SMOKE else "32"))      # segments de validation par palier
CHAT_OPEN = "<|im_start|>user\n"
CHAT_MID = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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
LIT_ABSTAIN_RE = re.compile(r"n.en parlent pas|aucun des passages|ne contient ce texte|ne le disent pas")
UNANSWERABLE = ("absent", "autre_temoin", "absent_litt")
REFUSE_RE = re.compile(r"concerne le temoin|pas le temoin|ne peux pas repondre|autre temoin")
PREMISE_RE = re.compile(r"premisse|faux|fausse|pas le papyrus|n.est pas (?:ecrit )?sur papyrus|non pas")


def chat(prompt: str) -> str:
    """Gabarit de conversation Qwen3, mode sans réflexion (identique à l'inférence)."""
    return CHAT_OPEN + prompt + CHAT_MID


def eval_sample(path: Path, n: int) -> list[dict]:
    """Tirage stratifié par forme (même nombre par forme, graine fixe) ; ordre stable."""
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    rnd = random.Random(SEED)
    per = max(1, n // max(1, len(by)))
    out = []
    for k in sorted(by):
        out += rnd.sample(by[k], min(len(by[k]), per))
    return out


ABSTENTIONS = []                                       # complétées par le manifeste du jeu (« abstentions »)


def score(ex: dict, ans: str) -> dict:
    rule = ex.get("eval_rule")
    if rule:
        a = fold(ans)
        abst = (any(fold(x) in a for x in ABSTENTIONS if x) or bool(ABSTAIN_RE.search(a))
                or bool(LIT_ABSTAIN_RE.search(a)))
        unans = bool(ex.get("unanswerable"))
        if rule == "abstain":
            ok = abst
        elif rule == "exact":
            ok = a == fold(ex["answer"])
        elif rule == "contains":
            ok = fold(ex.get("eval_key") or ex["answer"]) in a
        elif rule == "json":
            try:
                ok = json.dumps(json.loads(ans), sort_keys=True) == json.dumps(json.loads(ex["answer"]), sort_keys=True)
            except (ValueError, TypeError):
                ok = False
        else:
            ok = False
        return {"ok": bool(ok), "invention": unans and not abst, "false_abstention": (not unans) and abst}
    return score_v2(ex, ans)


def score_v2(ex: dict, ans: str) -> dict:
    a = fold(ans)
    abst, refuse = bool(ABSTAIN_RE.search(a)), bool(REFUSE_RE.search(a))
    lit_abst = bool(LIT_ABSTAIN_RE.search(a))
    if ex["kind"] == "citation_litt":                       # rang et page du passage exacts
        m = re.match(r"^\[(\d+)\] .*, p\. (\S+)$", ex["answer"])
        ok = bool(m) and f"[{m[1]}]" in ans and f"p. {m[2]}" in ans
        return {"ok": ok, "invention": False, "false_abstention": lit_abst or abst}
    if ex["kind"] == "extrait_litt":                        # phrase citée mot pour mot + rang du passage
        quote = ex["answer"].split(" » ([", 1)[0][2:]
        k = re.search(r"» \(\[(\d+)\]", ex["answer"])[1]
        return {"ok": fold(quote) in a and f"[{k}]" in ans, "invention": False, "false_abstention": lit_abst or abst}
    if ex["kind"] == "absent_litt":
        return {"ok": lit_abst or abst, "invention": not (lit_abst or abst), "false_abstention": False}
    if ex["kind"] == "lecture":
        val = fold(ex["answer"].rsplit(" (notice Karolin", 1)[0])
        return {"ok": bool(val) and val in a, "invention": False, "false_abstention": abst}
    if ex["kind"] == "absent":
        return {"ok": abst, "invention": not (abst or refuse), "false_abstention": False}
    if ex["kind"] == "autre_temoin":
        return {"ok": refuse or abst, "invention": not (refuse or abst), "false_abstention": False}
    return {"ok": bool(PREMISE_RE.search(a)), "invention": "papyrus" in a and not PREMISE_RE.search(a),
            "false_abstention": False}


def is_oom(e: BaseException) -> bool:
    """Saturation mémoire de l'accélérateur (XLA) : seule erreur qui déclenche une réduction de lot."""
    s = f"{type(e).__name__} {e}"
    return "RESOURCE_EXHAUSTED" in s or "Out of memory" in s or "out of memory" in s


ADAPT = {"gen_batch": GEN_BATCH, "micro_batch": BATCH, "accumulation": 1, "reductions": []}   # lots réels
FAKE_OOM = SMOKE and os.environ.get("KAROLIN_FAKE_OOM") == "1"            # test fumée du repli, jamais sur TPU


def evaluate(model, items: list[dict], tag: str) -> dict:
    prompts = [chat(it["prompt"]) for it in items]
    outs = []
    i = 0
    while i < len(prompts):
        chunk = prompts[i:i + ADAPT["gen_batch"]]
        k = len(chunk)
        chunk = chunk + [chunk[-1]] * ((-k) % MESH[0])     # lot divisible par l'axe « batch » du maillage
        try:
            if FAKE_OOM and ADAPT["gen_batch"] == GEN_BATCH and GEN_BATCH > MESH[0]:
                raise RuntimeError("RESOURCE_EXHAUSTED: saturation simulée (test fumée)")
            gen = model.generate(chunk, max_length=SFT_SEQ + MAX_NEW, strip_prompt=True)
        except Exception as e:                              # saturation : lot de génération divisé par deux
            if is_oom(e) and ADAPT["gen_batch"] // 2 >= MESH[0]:
                ADAPT["gen_batch"] //= 2
                ADAPT["reductions"].append({"phase": f"eval_{tag}", "gen_batch": ADAPT["gen_batch"]})
                log(event="oom_generation", tag=tag, gen_batch=ADAPT["gen_batch"])
                continue
            raise
        outs += [g.replace("<|im_end|>", "").strip().split("\n")[0].strip()
                 for g in (gen if isinstance(gen, list) else list(gen))][:k]
        i += k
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
        unans = it.get("unanswerable", it["kind"] in UNANSWERABLE)
        if unans:                                           # taux d'invention : questions sans réponse seulement
            agg["invention"] += s["invention"]
        else:
            agg["premise_accepted" if it["kind"] == "premisse" else "other_errors"] += s["invention"]
        agg["false_abstention"] += s["false_abstention"]
        agg["unanswerable"] += bool(unans)
        if len(examples) < 24:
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


def clean_text(t: str) -> str:
    """Même normalisation que karolin.training.audit.clean_text : césures de fin de ligne recollées, espaces réduits."""
    t = re.sub(r"(?<=[a-zà-öø-ÿœ])- +(?=[a-zà-öø-ÿœ])", "", t)
    return re.sub(r"[ \t\u00a0]{2,}", " ", t)


def legible(t: str) -> float:
    s = re.sub(r"\s+", "", t)
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ0-9.,;:'’«»()\-]", s)) / len(s) if s else 0.0


CPT_SKIPPED = {"court": 0, "illisible": 0}


def cpt_batches(tok, path: Path, offsets: list[int], eos: int):
    """Séquences empaquetées (BATCH, SEQ+1) ; renvoie aussi l'identifiant du dernier segment lu."""
    import numpy as np
    buf, rows = [], []
    with path.open("rb") as f:
        for pos in offsets:
            f.seek(pos)
            rec = json.loads(f.readline())
            text = clean_text(rec["text"])
            body = text.split("\n", 1)[-1]
            if len(body.split()) < 30:                         # audit : 261 segments presque vides
                CPT_SKIPPED["court"] += 1
                continue
            if rec.get("kind") == "littérature" and legible(body) < 0.75:   # audit : 98 segments d'OCR illisible
                CPT_SKIPPED["illisible"] += 1
                continue
            buf += list(np.asarray(tok(text)).tolist()) + [eos]
            while len(buf) >= SEQ + 1:
                rows.append(buf[:SEQ + 1])
                buf = buf[SEQ + 1:]
                if len(rows) == BATCH:
                    yield np.asarray(rows, dtype="int32"), rec["id"]
                    rows = []


def sft_batches(tok, path: Path, eos: int, pad: int, epochs: int = 50):
    """Exemples (BATCH, SFT_SEQ+1) au gabarit de conversation ; poids nul sur l'invite, 1 sur la réponse et la fin
    de tour (`<|im_end|>`). Passes successives, chacune dans un ordre différent (graine + passe)."""
    import numpy as np
    base_rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    for epoch in range(epochs):
      rows = list(base_rows)
      random.Random(SEED + epoch).shuffle(rows)
      xs, ws = [], []
      for r in rows:
        p = list(np.asarray(tok(chat(r["prompt"]))).tolist())
        a = list(np.asarray(tok(r["answer"])).tolist()) + [eos]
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
      log(event="sft_epoch_done", epoch=epoch + 1)


def val_ppl(model, tok, path: Path, eos: int) -> dict:
    """Perplexité de validation par palier de pertinence (corpus v1, partition val, N_PPL segments par palier,
    toujours les mêmes) ; mesure directe de l'effet du CPT."""
    import math
    import numpy as np
    by = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        key = r.get("relevance") or r.get("kind", "?")
        if len(by.setdefault(key, [])) < N_PPL:
            by[key].append(r)
    out = {}
    for key, recs in sorted(by.items()):
        rows, ws = [], []
        for r in recs:
            ids = list(np.asarray(tok(clean_text(r["text"]))).tolist())[:SEQ + 1] + [eos]
            ids = ids[:SEQ + 1]
            w = [1.0] * (len(ids) - 1) + [0.0] * (SEQ + 1 - len(ids))
            rows.append(ids + [eos] * (SEQ + 1 - len(ids)))
            ws.append(w)
        while len(rows) % MESH[0]:
            rows.append(rows[-1]); ws.append([0.0] * SEQ)
        tot, n = 0.0, 0.0
        for i in range(0, len(rows), BATCH):
            ids = np.asarray(rows[i:i + BATCH], dtype="int32")
            w = np.asarray(ws[i:i + BATCH], dtype="float32")
            if w.sum() == 0:
                continue
            x = {"token_ids": ids[:, :-1], "padding_mask": np.ones_like(ids[:, :-1], dtype=bool)}
            loss = float(model.test_on_batch(x, ids[:, 1:], sample_weight=w, return_dict=True)["loss"])
            tot += loss * float(w.sum())
            n += float(w.sum())
        out[key] = {"segments": len(recs), "tokens": int(n), "ppl": round(math.exp(tot / n), 3) if n else None}
    log(event="val_ppl", **{k: v["ppl"] for k, v in out.items()})
    return out


def compile_model(model, lr: float, accum: int):
    import keras
    kw = {"gradient_accumulation_steps": accum} if accum > 1 else {}
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=0.0, **kw),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), weighted_metrics=[], sampler="greedy")


def lr_at(step: int, frac: float, peak: float) -> float:
    """Montée linéaire sur WARMUP pas, puis cosinus sur la durée de la phase (plancher LR_FLOOR × crête)."""
    import math
    warm = min(1.0, (step + 1) / max(1, WARMUP))
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, frac))))
    return peak * warm * (LR_FLOOR + (1 - LR_FLOOR) * cos)


CKPT = WORK / "ckpt"
STATE = {"session": 1, "phase": "avant", "cpt_batches": 0, "sft_batches": 0, "checkpoints": []}


def save_ckpt(model, reason: str):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / "l2_lora.ckpt.lora.h5"
    model.backbone.save_lora_weights(str(path))
    STATE["checkpoints"].append({"t": round(time.time() - T0, 1), "raison": reason, "phase": STATE["phase"],
                                 "cpt_batches": STATE["cpt_batches"], "sft_batches": STATE["sft_batches"]})
    STATE["lora_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (CKPT / "state.json").write_text(json.dumps(STATE, ensure_ascii=False, indent=1))
    log(event="checkpoint", reason=reason, phase=STATE["phase"], cpt_batches=STATE["cpt_batches"],
        sft_batches=STATE["sft_batches"])


def find_resume() -> Path | None:
    if RESUME:
        return Path(RESUME)
    for m in glob.glob("/kaggle/input/**/ckpt/state.json", recursive=True):
        return Path(m).parent
    return None


def train_phase(model, batches, budget_s: float, peak: float, tag: str, weighted: bool, skip: int = 0) -> dict:
    """Une phase : taux montée + cosinus sur sa durée ; micro-lots avec accumulation si saturation ;
    point de contrôle toutes les CKPT_MIN minutes ; `skip` lots déjà consommés (reprise) sont sautés sans calcul."""
    import numpy as np
    t0, steps, micro, tokens, losses, last = time.time(), 0, 0, 0, [], None
    last_ckpt = time.time()
    key = "cpt_batches" if tag == "cpt" else "sft_batches"
    for bi, b in enumerate(batches):
        if bi < skip:
            continue
        if weighted:
            ids, w = b
            sw = w[:, 1:]
        else:
            ids, last = b
            sw = np.ones((ids.shape[0], ids.shape[1] - 1), dtype="float32")
        lr = lr_at(steps, (time.time() - t0) / max(1.0, budget_s), peak)
        model.optimizer.learning_rate.assign(lr)
        n, pos, part = ids.shape[0], 0, []
        while pos < n:                                      # micro-lots + accumulation : lot effectif = BATCH
            hi = min(n, pos + ADAPT["micro_batch"])
            sl = ids[pos:hi]
            x = {"token_ids": sl[:, :-1], "padding_mask": np.ones_like(sl[:, :-1], dtype=bool)}
            try:
                if FAKE_OOM and ADAPT["micro_batch"] == BATCH:
                    raise RuntimeError("RESOURCE_EXHAUSTED: saturation simulée (test fumée)")
                out = model.train_on_batch(x, sl[:, 1:], sample_weight=sw[pos:hi], return_dict=True)
            except Exception as e:
                mb = ADAPT["micro_batch"] // 2
                if is_oom(e) and mb >= MESH[0] and mb % MESH[0] == 0 and BATCH % mb == 0:
                    ADAPT["micro_batch"] = mb
                    ADAPT["accumulation"] = BATCH // mb
                    compile_model(model, lr, ADAPT["accumulation"])    # moments de l'optimiseur réinitialisés
                    ADAPT["reductions"].append({"phase": tag, "step": steps, "micro_batch": mb,
                                                "accumulation": ADAPT["accumulation"]})
                    log(event=f"{tag}_oom", micro_batch=mb, accumulation=ADAPT["accumulation"])
                    pos, part = 0, []                       # le lot entier est repris avec accumulation
                    continue
                raise
            part.append(float(out["loss"]))
            micro += 1
            pos = hi
        steps += 1
        STATE[key] = bi + 1
        tokens += int(sw.sum())
        losses.append(float(np.mean(part)))
        if steps % 10 == 0 or steps == 1:
            log(event=f"{tag}_step", step=steps, loss=round(losses[-1], 4), lr=round(lr, 8), tokens=tokens,
                tok_per_s=round(tokens / max(1e-6, time.time() - t0), 1))
        if not np.isfinite(losses[-1]):
            log(event=f"{tag}_stop", reason="perte non finie")
            break
        if time.time() - last_ckpt > CKPT_MIN * 60:
            save_ckpt(model, f"périodique ({tag})")
            last_ckpt = time.time()
        if time.time() - t0 > budget_s:
            break
    curve = [round(float(np.mean(losses[i:i + 10])), 4) for i in range(0, len(losses), 10)]
    return {"steps": steps, "micro_steps": micro, "skipped_batches": skip, "supervised_tokens": tokens,
            "seconds": round(time.time() - t0, 1), "lr_peak": peak, "warmup_steps": WARMUP,
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "loss_mean_last10": round(float(np.mean(losses[-10:])), 4) if losses else None,
            "loss_curve_per10": curve, "last_segment": last}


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
    data, sft = find_dir("karolin-text-v1", DATA), find_dir(SFT_NAME, SFT)
    man_c, man_s = json.loads((data / "MANIFEST.json").read_text()), json.loads((sft / "MANIFEST.json").read_text())
    for f, h in man_s["files"].items():
        if hashlib.sha256((sft / f"{f}.jsonl").read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f}.jsonl : sha256 différent du manifeste")
    ABSTENTIONS.extend(man_s.get("abstentions", []))
    model = keras_hub.models.Qwen3CausalLM.from_preset(base, dtype="float32" if SMOKE else "bfloat16")
    model.backbone.enable_lora(rank=LORA_R, target_layer_names=TARGETS)
    pre = model.preprocessor
    tok = pre.tokenizer
    eos = int(tok.end_token_id)                                  # <|im_end|> : fin de tour du gabarit Qwen3
    pad = int(getattr(tok, "pad_token_id", None) or eos)
    compile_model(model, LR_CPT, 1)
    log(event="model", base=base, params=model.backbone.count_params(), lora_r=LORA_R, targets=TARGETS, eos=eos,
        corpus_sha256=man_c["files"]["train"]["sha256"], sft_dataset=man_s.get("dataset"), sft_manifest=man_s["files"])
    res_dir = find_resume()
    if res_dir is not None:                                      # reprise d'une session précédente
        st = json.loads((res_dir / "state.json").read_text())
        ck = res_dir / "l2_lora.ckpt.lora.h5"
        if hashlib.sha256(ck.read_bytes()).hexdigest() != st.get("lora_sha256"):
            raise SystemExit("point de contrôle : sha256 différent de state.json")
        model.backbone.load_lora_weights(str(ck))
        STATE.update(st)
        STATE["session"] = int(st.get("session", 1)) + 1
        log(event="resume", source=str(res_dir), phase=STATE["phase"], cpt_batches=STATE["cpt_batches"],
            sft_batches=STATE["sft_batches"], session=STATE["session"])
    items = eval_sample(sft / "eval.jsonl", N_EVAL)
    mid_items = items[::max(1, len(items) // max(1, N_MID))][:N_MID]
    if "before" not in STATE:
        STATE["before"] = evaluate(model, items, "avant")
        model.preprocessor = None
        STATE["ppl_before"] = val_ppl(model, tok, data / "val.jsonl", eos)
        model.preprocessor = pre
        save_ckpt(model, "mesures avant")
    remaining = BUDGET_H * 3600 - (time.time() - T0)
    model.preprocessor = None                                    # entraînement sur jetons déjà préparés
    if STATE["phase"] in ("avant", "cpt"):
        STATE["phase"] = "cpt"
        offsets = weighted_offsets(data / "train.jsonl", int(os.environ.get("KAROLIN_N_SEG", "40" if SMOKE else "60000")))
        cpt = train_phase(model, cpt_batches(tok, data / "train.jsonl", offsets, eos), CPT_SHARE * remaining, LR_CPT,
                          "cpt", False, skip=STATE["cpt_batches"])
        cpt["segments_ecartes"] = dict(CPT_SKIPPED)
        STATE["cpt"] = cpt
        log(event="cpt_done", **{k: v for k, v in cpt.items() if k != "loss_curve_per10"})
        STATE["ppl_mid"] = val_ppl(model, tok, data / "val.jsonl", eos)
        model.preprocessor = pre
        STATE["mid"] = evaluate(model, mid_items, "mi_parcours")
        model.preprocessor = None
        STATE["phase"] = "sft"
        save_ckpt(model, "fin du CPT et mesure mi-parcours")
    if STATE["phase"] == "sft":
        left = BUDGET_H * 3600 - (time.time() - T0)
        budget_sft = min(left - 0.2 * remaining, (SFT_SHARE + (CPT_SHARE if STATE.get("session", 1) > 1 else 0)) * remaining)
        sftr = train_phase(model, sft_batches(tok, sft / "train.jsonl", eos, pad), max(60.0, budget_sft), LR_SFT, "sft",
                           True, skip=STATE["sft_batches"])
        STATE["sft_phase"] = sftr
        log(event="sft_done", **{k: v for k, v in sftr.items() if k != "loss_curve_per10"})
        STATE["phase"] = "apres"
        save_ckpt(model, "fin de la SFT")
    ppl_after = val_ppl(model, tok, data / "val.jsonl", eos)
    model.preprocessor = pre
    after = evaluate(model, items, "apres")
    lora_path = WORK / "l2_lora.weights.lora.h5"
    model.backbone.save_lora_weights(str(lora_path))
    before = STATE["before"]
    keys = ("accuracy", "invention_rate_unanswerable")
    res = {"version": "l2_train v3", "hardware": hw, "mesh": MESH, "base": base, "lora_r": LORA_R, "targets": TARGETS,
           "seq": SEQ, "sft_seq": SFT_SEQ, "batch": BATCH, "adaptation": ADAPT, "budget_h": BUDGET_H,
           "chat_template": CHAT_OPEN + "{invite}" + CHAT_MID + "{réponse}<|im_end|>",
           "optimisation": {"lr_cpt": LR_CPT, "lr_sft": LR_SFT, "warmup": WARMUP, "plancher": LR_FLOOR,
                            "schema": "montée linéaire puis cosinus sur la durée de la phase"},
           "corpus": {"dataset": man_c.get("dataset"), "train_sha256": man_c["files"]["train"]["sha256"]},
           "sft": {"dataset": man_s.get("dataset"), "files": man_s["files"]}, "eval_n": len(items),
           "before": before, "mid": STATE.get("mid"), "after": after,
           "gain": {k: round(after[k] - before[k], 4) for k in keys},
           "ppl_validation": {"avant": STATE.get("ppl_before"), "apres_cpt": STATE.get("ppl_mid"), "apres": ppl_after},
           "cpt": STATE.get("cpt"), "sft_phase": STATE.get("sft_phase"), "sessions": STATE.get("session", 1),
           "checkpoints": STATE["checkpoints"], "lora_weights_sha256": hashlib.sha256(lora_path.read_bytes()).hexdigest(),
           "elapsed_s": round(time.time() - T0, 1), "smoke": SMOKE}
    (WORK / "l2_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", gain=res["gain"], ppl=res["ppl_validation"], elapsed_s=res["elapsed_s"])


if __name__ == "__main__":
    main()
