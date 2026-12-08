"""KAROLIN L2 v3 — variante GPU (T4, PyTorch QLoRA) du protocole TPU `kaggle/l2_train`, avec reprise.

Pourquoi : la demande TPU v5e-8 reste en file sans démarrer (plus de 30 h cumulées, D-029/D-030) ; le GPU T4
du compte est disponible. Même protocole, mêmes jeux, même notation que `kaggle/l2_train/l2_train.py` :
les fonctions de protocole (gabarit, tirage, notation, données, taux) sont recopiées À L'IDENTIQUE et un test
(`tests/test_l2_gpu_parity.py`) vérifie qu'elles le restent.

Différences, toutes consignées dans `l2_results.json` :
  - Qwen3-8B post-entraîné en 4 bits NF4 (bitsandbytes), calcul fp16 (le T4 n'a pas de bf16), LoRA r=32 sur
    les 7 projections (alpha = r, comme KerasHub), contrôle de gradient ; un seul T4 ;
  - lot effectif BATCH=16 par micro-lots + accumulation (repli automatique si saturation mémoire) ;
  - points de contrôle PEFT toutes les KAROLIN_CKPT_MIN minutes (`ckpt/adapter/` + `ckpt/state.json`) :
    si le quota réel du compte coupe la session (l'API annonce 6 h, la page du compte 30 h), au plus
    l'intervalle courant est perdu ; une session suivante reprend (sortie de celle-ci montée en entrée).
Protocole : mesures AVANT (questions tenues à l'écart + perplexité par palier), CPT pondéré, mesure
MI-PARCOURS, SFT (perte sur la réponse seulement), mesures APRÈS ; gain déclaré même nul ou négatif.

KAROLIN_SMOKE=1 : test CPU (Qwen3-0.6B en float32, quelques pas, reprise) avant toute minute de GPU.
"""
from __future__ import annotations
import os  # sonde GPU courte (générée par kaggle/l2_gpu/make_probe.py ; ne pas modifier à la main)
for _k, _v in {"KAROLIN_BUDGET_H": "0.3", "KAROLIN_N_EVAL": "16", "KAROLIN_N_MID": "8", "KAROLIN_N_PPL": "4",
               "KAROLIN_CKPT_MIN": "5", "KAROLIN_N_SEG": "400"}.items():
    os.environ.setdefault(_k, _v)

import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
BASE = os.environ.get("KAROLIN_BASE", "")
DATA = os.environ.get("KAROLIN_DATA", "")
SFT = os.environ.get("KAROLIN_SFT", "")
SFT_NAME = os.environ.get("KAROLIN_SFT_NAME", "karolin-grounded-sft-v3")
TEXT_NAME = os.environ.get("KAROLIN_TEXT_NAME", "karolin-text-v2")   # v2 : v1 + textes d'actes et fiches du site (D-032)
RESUME = os.environ.get("KAROLIN_RESUME", "")
BUDGET_H = float(os.environ.get("KAROLIN_BUDGET_H", "0.06" if SMOKE else "7.5"))
CKPT_MIN = float(os.environ.get("KAROLIN_CKPT_MIN", "0.3" if SMOKE else "20"))
SEQ = int(os.environ.get("KAROLIN_SEQ", "64" if SMOKE else "1024"))
SFT_SEQ = int(os.environ.get("KAROLIN_SFT_SEQ", "384" if SMOKE else "512"))
BATCH = int(os.environ.get("KAROLIN_BATCH", "4" if SMOKE else "16"))
MICRO = int(os.environ.get("KAROLIN_MICRO", "2" if SMOKE else "2"))
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "4" if SMOKE else "32"))
N_EVAL = int(os.environ.get("KAROLIN_N_EVAL", "8" if SMOKE else "400"))
GEN_BATCH = int(os.environ.get("KAROLIN_GEN_BATCH", "4" if SMOKE else "16"))
MAX_NEW = int(os.environ.get("KAROLIN_MAX_NEW", "8" if SMOKE else "120"))
CPT_SHARE, SFT_SHARE = 0.35, 0.45
LR_CPT, LR_SFT = 5e-5, 1e-4
WARMUP = int(os.environ.get("KAROLIN_WARMUP", "2" if SMOKE else "30"))
LR_FLOOR = 0.1
N_MID = int(os.environ.get("KAROLIN_N_MID", "4" if SMOKE else "112"))
N_PPL = int(os.environ.get("KAROLIN_N_PPL", "2" if SMOKE else "32"))
STOP_AFTER = os.environ.get("KAROLIN_STOP_AFTER", "")      # test fumée de la reprise : arrêt simulé après une phase
CHAT_OPEN = "<|im_start|>user\n"
CHAT_MID = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 1364
WEIGHT = re.compile(rb'"weight": ([0-9.]+)')
T0 = time.time()
LOG = WORK / "l2_log.jsonl"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ protocole (copie exacte de l2_train.py)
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


def lr_at(step: int, frac: float, peak: float) -> float:
    """Montée linéaire sur WARMUP pas, puis cosinus sur la durée de la phase (plancher LR_FLOOR × crête)."""
    import math
    warm = min(1.0, (step + 1) / max(1, WARMUP))
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, frac))))
    return peak * warm * (LR_FLOOR + (1 - LR_FLOOR) * cos)


# ------------------------------------------------------------------ matériel, modèle (PyTorch)
import torch  # noqa: E402

ADAPT = {"gen_batch": GEN_BATCH, "micro_batch": MICRO, "accumulation": BATCH // MICRO, "reductions": []}
CPT_SKIPPED = {"court": 0, "illisible": 0}


def hardware() -> dict:
    hw = {"cuda": torch.cuda.is_available(), "gpus": [], "torch": torch.__version__}
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        hw["gpus"].append({"name": p.name, "mem_gb": round(p.total_memory / 2**30, 1), "cc": f"{p.major}.{p.minor}"})
    return hw


def ensure_deps() -> dict:
    import importlib
    vers = {}
    for m in ["peft"] + ([] if SMOKE else ["bitsandbytes"]):
        try:
            vers[m] = importlib.import_module(m).__version__
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", m], check=False)
            vers[m] = importlib.import_module(m).__version__ + " (installé par pip)"
    import transformers
    vers["transformers"] = transformers.__version__
    return vers


def find_base() -> str:
    if BASE:
        return BASE
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors"))})
    if not cands:
        raise SystemExit("modèle de base introuvable (entrée Kaggle Models non montée)")
    return cands[0]


def dev(model):
    return next(p.device for p in model.parameters())


def load_model(base: str, resume: Path | None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if torch.cuda.is_available() and not SMOKE:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
        kw["dtype"] = torch.float16
    else:
        kw["dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.get_input_embeddings().to(torch.float16)        # ≈ 1,2 Go libérés (embeddings non entraînés)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if resume is not None:
        model = PeftModel.from_pretrained(model, str(resume / "adapter"), is_trainable=True)
    else:
        cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_R, lora_dropout=0.0, target_modules=TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():                         # paramètres LoRA en fp32 (mise à l'échelle fp16)
        if p.requires_grad:
            p.data = p.data.float()
    return tok, model


# ------------------------------------------------------------------ évaluation
@torch.no_grad()
def generate(model, tok, prompts: list[str]) -> list[str]:
    model.eval()
    side, tok.padding_side = tok.padding_side, "left"
    stops = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} if isinstance(i, int) and i >= 0]
    outs, i = [], 0
    while i < len(prompts):
        chunk = prompts[i:i + ADAPT["gen_batch"]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev(model))
        try:
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id,
                                 eos_token_id=stops, use_cache=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if ADAPT["gen_batch"] > 1:
                ADAPT["gen_batch"] //= 2
                ADAPT["reductions"].append({"phase": "eval", "gen_batch": ADAPT["gen_batch"]})
                log(event="oom_generation", gen_batch=ADAPT["gen_batch"])
                continue
            raise
        for row in out[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).replace("<|im_end|>", "").strip().split("\n")[0].strip())
        i += len(chunk)
    tok.padding_side = side
    return outs


def evaluate(model, tok, items: list[dict], tag: str) -> dict:
    t0 = time.time()
    outs = generate(model, tok, [chat(it["prompt"]) for it in items])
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
        if unans:
            agg["invention"] += s["invention"]
        else:
            agg["premise_accepted" if it["kind"] == "premisse" else "other_errors"] += s["invention"]
        agg["false_abstention"] += s["false_abstention"]
        agg["unanswerable"] += bool(unans)
        if len(examples) < 24:
            examples.append({"kind": it["kind"], "attendu": it["answer"], "obtenu": ans})
    res = {**agg, "accuracy": round(agg["ok"] / max(1, agg["n"]), 4),
           "invention_rate_unanswerable": round(agg["invention"] / max(1, agg["unanswerable"]), 4),
           "by_kind": {k: {**v, "accuracy": round(v["ok"] / v["n"], 4)} for k, v in by.items()},
           "examples": examples, "seconds": round(time.time() - t0, 1)}
    log(event=f"eval_{tag}", **{k: v for k, v in res.items() if k != "examples"})
    return res


@torch.no_grad()
def val_ppl(model, tok, path: Path) -> dict:
    model.eval()
    by = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        key = r.get("relevance") or r.get("kind", "?")
        if len(by.setdefault(key, [])) < N_PPL:
            by[key].append(r)
    out = {}
    for key, recs in sorted(by.items()):
        tot, n = 0.0, 0
        for r in recs:
            ids = tok(clean_text(r["text"]), return_tensors="pt", add_special_tokens=False)["input_ids"][:, :SEQ + 1]
            if ids.shape[1] < 2:
                continue
            ids = ids.to(dev(model))
            loss = model(input_ids=ids, labels=ids).loss
            k = ids.shape[1] - 1
            tot += float(loss) * k
            n += k
        out[key] = {"segments": len(recs), "tokens": n, "ppl": round(math.exp(tot / n), 3) if n else None}
    log(event="val_ppl", **{k: v["ppl"] for k, v in out.items()})
    return out


# ------------------------------------------------------------------ données (lots identiques au protocole TPU)
def cpt_batches(tok, path: Path, offsets: list[int], eos: int):
    import numpy as np
    buf, rows = [], []
    with path.open("rb") as f:
        for pos in offsets:
            f.seek(pos)
            rec = json.loads(f.readline())
            text = clean_text(rec["text"])
            body = text.split("\n", 1)[-1]
            if len(body.split()) < 30:
                CPT_SKIPPED["court"] += 1
                continue
            if rec.get("kind") == "littérature" and legible(body) < 0.75:
                CPT_SKIPPED["illisible"] += 1
                continue
            buf += tok(text, add_special_tokens=False)["input_ids"] + [eos]
            while len(buf) >= SEQ + 1:
                rows.append(buf[:SEQ + 1])
                buf = buf[SEQ + 1:]
                if len(rows) == BATCH:
                    yield np.asarray(rows, dtype="int64"), rec["id"]
                    rows = []


def sft_batches(tok, path: Path, eos: int, pad: int, epochs: int = 50):
    import numpy as np
    base_rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    for epoch in range(epochs):
        rows = list(base_rows)
        random.Random(SEED + epoch).shuffle(rows)
        xs, ws = [], []
        for r in rows:
            p = tok(chat(r["prompt"]), add_special_tokens=False)["input_ids"]
            a = tok(r["answer"], add_special_tokens=False)["input_ids"] + [eos]
            ids = (p + a)[-(SFT_SEQ + 1):]
            n_ans = min(len(a), len(ids) - 1)
            start = len(ids) - n_ans
            ids = ids + [pad] * (SFT_SEQ + 1 - len(ids))
            w = [0.0] * (SFT_SEQ + 1)
            for j in range(start, start + n_ans):
                w[j] = 1.0
            xs.append(ids)
            ws.append(w)
            if len(xs) == BATCH:
                yield np.asarray(xs, dtype="int64"), np.asarray(ws, dtype="float32")
                xs, ws = [], []
        log(event="sft_epoch_done", epoch=epoch + 1)


# ------------------------------------------------------------------ points de contrôle
CKPT = WORK / "ckpt"
STATE = {"session": 1, "phase": "avant", "cpt_batches": 0, "sft_batches": 0, "checkpoints": []}


def _adapter_sha(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(d.glob("*")):
        if f.is_file():
            h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def save_ckpt(model, reason: str):
    CKPT.mkdir(parents=True, exist_ok=True)
    tmp = CKPT / "adapter.tmp"
    model.save_pretrained(str(tmp))
    final = CKPT / "adapter"
    if final.exists():
        import shutil
        shutil.rmtree(final)
    tmp.rename(final)
    STATE["checkpoints"].append({"t": round(time.time() - T0, 1), "raison": reason, "phase": STATE["phase"],
                                 "cpt_batches": STATE["cpt_batches"], "sft_batches": STATE["sft_batches"]})
    STATE["adapter_sha256"] = _adapter_sha(final)
    (CKPT / "state.json").write_text(json.dumps(STATE, ensure_ascii=False, indent=1))
    log(event="checkpoint", reason=reason, phase=STATE["phase"], cpt_batches=STATE["cpt_batches"],
        sft_batches=STATE["sft_batches"])


def find_resume() -> Path | None:
    if RESUME:
        return Path(RESUME)
    for m in glob.glob("/kaggle/input/**/ckpt/state.json", recursive=True):
        return Path(m).parent
    return None


# ------------------------------------------------------------------ entraînement
def train_phase(model, batches, budget_s: float, peak: float, tag: str, weighted: bool, skip: int = 0) -> dict:
    import numpy as np
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=peak, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available() and not SMOKE)
    t0, steps, micro, tokens, losses, last, nonfinite = time.time(), 0, 0, 0, [], None, 0
    last_ckpt = time.time()
    key = "cpt_batches" if tag == "cpt" else "sft_batches"
    for bi, b in enumerate(batches):
        if bi < skip:
            continue
        if weighted:
            ids, w = b
        else:
            ids, last = b
            w = np.ones_like(ids, dtype="float32")
        lr = lr_at(steps, (time.time() - t0) / max(1.0, budget_s), peak)
        for g in opt.param_groups:
            g["lr"] = lr
        n, pos, part = ids.shape[0], 0, []
        while pos < n:
            hi = min(n, pos + ADAPT["micro_batch"])
            x = torch.as_tensor(ids[pos:hi]).to(dev(model))
            lab = x.clone()
            lab[torch.as_tensor(w[pos:hi]).to(dev(model)) == 0] = -100
            lab[:, 0] = -100
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available() and not SMOKE):
                    loss = model(input_ids=x, labels=lab).loss
                scaler.scale(loss * (hi - pos) / n).backward()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True)
                mb = ADAPT["micro_batch"] // 2
                if mb < 1:
                    raise
                ADAPT["micro_batch"], ADAPT["accumulation"] = mb, max(1, BATCH // mb)
                ADAPT["reductions"].append({"phase": tag, "step": steps, "micro_batch": mb})
                log(event=f"{tag}_oom", micro_batch=mb)
                pos, part = 0, []
                continue
            part.append(float(loss.detach()))
            micro += 1
            pos = hi
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(gn):
            nonfinite += 1
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        steps += 1
        STATE[key] = bi + 1
        tokens += int(w[:, 1:].sum())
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
            "steps_non_finite_grad": nonfinite, "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "loss_mean_last10": round(float(np.mean(losses[-10:])), 4) if losses else None,
            "loss_curve_per10": curve, "last_segment": last}


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    hw = hardware()
    hw["packages"] = ensure_deps()
    log(event="hardware", smoke=SMOKE, **hw)
    if not SMOKE and not hw["gpus"]:
        raise SystemExit("GPU attendu, absent : arrêt avant tout calcul")
    base = find_base()
    data, sft = find_dir(TEXT_NAME, DATA), find_dir(SFT_NAME, SFT)
    man_c, man_s = json.loads((data / "MANIFEST.json").read_text()), json.loads((sft / "MANIFEST.json").read_text())
    for f, h in man_s["files"].items():
        if hashlib.sha256((sft / f"{f}.jsonl").read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f}.jsonl : sha256 différent du manifeste")
    ABSTENTIONS.extend(man_s.get("abstentions", []))
    res_dir = find_resume()
    if res_dir is not None:
        st = json.loads((res_dir / "state.json").read_text())
        if _adapter_sha(res_dir / "adapter") != st.get("adapter_sha256"):
            raise SystemExit("point de contrôle : sha256 différent de state.json")
    tok, model = load_model(base, res_dir)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    eos = eos if isinstance(eos, int) and eos >= 0 else tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(event="model", base=base, lora_r=LORA_R, targets=TARGETS, trainable=n_tr, eos=eos,
        corpus_sha256=man_c["files"]["train"]["sha256"], sft_dataset=man_s.get("dataset"))
    if res_dir is not None:
        STATE.update(json.loads((res_dir / "state.json").read_text()))
        STATE["session"] = int(STATE.get("session", 1)) + 1
        log(event="resume", source=str(res_dir), phase=STATE["phase"], cpt_batches=STATE["cpt_batches"],
            sft_batches=STATE["sft_batches"], session=STATE["session"])
    items = eval_sample(sft / "eval.jsonl", N_EVAL)
    mid_items = items[::max(1, len(items) // max(1, N_MID))][:N_MID]
    if "before" not in STATE:
        STATE["before"] = evaluate(model, tok, items, "avant")
        STATE["ppl_before"] = val_ppl(model, tok, data / "val.jsonl")
        save_ckpt(model, "mesures avant")
    remaining = BUDGET_H * 3600 - (time.time() - T0)
    if STATE["phase"] in ("avant", "cpt"):
        STATE["phase"] = "cpt"
        offsets = weighted_offsets(data / "train.jsonl", int(os.environ.get("KAROLIN_N_SEG", "40" if SMOKE else "60000")))
        cpt = train_phase(model, cpt_batches(tok, data / "train.jsonl", offsets, eos), CPT_SHARE * remaining, LR_CPT,
                          "cpt", False, skip=STATE["cpt_batches"])
        cpt["segments_ecartes"] = dict(CPT_SKIPPED)
        STATE["cpt"] = cpt
        log(event="cpt_done", **{k: v for k, v in cpt.items() if k != "loss_curve_per10"})
        STATE["ppl_mid"] = val_ppl(model, tok, data / "val.jsonl")
        STATE["mid"] = evaluate(model, tok, mid_items, "mi_parcours")
        STATE["phase"] = "sft"
        save_ckpt(model, "fin du CPT et mesure mi-parcours")
        if STOP_AFTER == "cpt":
            log(event="arret_simule", after="cpt"); return
    if STATE["phase"] == "sft":
        left = BUDGET_H * 3600 - (time.time() - T0)
        budget_sft = min(left - 0.2 * remaining, (SFT_SHARE + (CPT_SHARE if STATE.get("session", 1) > 1 else 0)) * remaining)
        sftr = train_phase(model, sft_batches(tok, sft / "train.jsonl", eos, pad), max(60.0, budget_sft), LR_SFT, "sft",
                           True, skip=STATE["sft_batches"])
        STATE["sft_phase"] = sftr
        log(event="sft_done", **{k: v for k, v in sftr.items() if k != "loss_curve_per10"})
        STATE["phase"] = "apres"
        save_ckpt(model, "fin de la SFT")
    ppl_after = val_ppl(model, tok, data / "val.jsonl")
    after = evaluate(model, tok, items, "apres")
    out_dir = WORK / "l2_adapter"
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    before = STATE["before"]
    keys = ("accuracy", "invention_rate_unanswerable")
    res = {"version": "l2_gpu v3", "backend": "PyTorch + PEFT QLoRA (NF4, fp16) sur un T4", "hardware": hw,
           "base": base, "lora_r": LORA_R, "lora_alpha": LORA_R, "targets": TARGETS, "seq": SEQ, "sft_seq": SFT_SEQ,
           "batch": BATCH, "adaptation": ADAPT, "budget_h": BUDGET_H,
           "chat_template": CHAT_OPEN + "{invite}" + CHAT_MID + "{réponse}<|im_end|>",
           "optimisation": {"lr_cpt": LR_CPT, "lr_sft": LR_SFT, "warmup": WARMUP, "plancher": LR_FLOOR,
                            "schema": "montée linéaire puis cosinus sur la durée de la phase"},
           "corpus": {"dataset": man_c.get("dataset"), "train_sha256": man_c["files"]["train"]["sha256"]},
           "sft": {"dataset": man_s.get("dataset"), "files": man_s["files"]}, "eval_n": len(items),
           "before": before, "mid": STATE.get("mid"), "after": after,
           "gain": {k: round(after[k] - before[k], 4) for k in keys},
           "ppl_validation": {"avant": STATE.get("ppl_before"), "apres_cpt": STATE.get("ppl_mid"), "apres": ppl_after},
           "cpt": STATE.get("cpt"), "sft_phase": STATE.get("sft_phase"), "sessions": STATE.get("session", 1),
           "checkpoints": STATE["checkpoints"], "adapter_sha256": _adapter_sha(out_dir),
           "elapsed_s": round(time.time() - T0, 1), "smoke": SMOKE}
    (WORK / "l2_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", gain=res["gain"], ppl=res["ppl_validation"], elapsed_s=res["elapsed_s"])


if __name__ == "__main__":
    main()
