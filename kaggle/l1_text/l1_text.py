"""KAROLIN L1 — adaptation QLoRA d'un LLM ouvert au corpus texte KAROLIN v0, avec mesure avant/après.

Protocole (cahier §20-22, §25.2) :
  0. Matériel vérifié depuis le noyau (GPU attendus, mémoire) ; arrêt immédiat si absent.
  1. Évaluation AVANT adaptation, sur le modèle de base inchangé :
       - perplexité sur la partition `val` (publications jamais vues) ;
       - sondes de mémoire exacte (`probes_eval`) : exactitude normalisée sur les champs renseignés,
         abstention correcte sur les champs vides, taux d'invention (réponse donnée là où la notice
         est muette).
  2. Pré-entraînement continu (CPT) sur `train` : les fiches (palier 0) répétées CARD_EPOCHS fois,
     entrelacées par parts de jetons (CARD_SHARE) avec la littérature dans l'ordre de priorité du
     manifeste (bibliographie et dépôts, puis découvertes, puis volumes entiers), mélange à l'intérieur
     d'un palier, séquences empaquetées ; durée bornée par le budget restant après l'évaluation AVANT.
  3. Supervision (SFT) sur `probes_train`, par lots : perte sur la réponse seulement.
  4. Évaluation APRÈS, identique à l'étape 1 ; gain = après − avant (déclaré même s'il est nul ou
     négatif).
  5. Sorties : adaptateur LoRA, métriques, courbes de perte, données réellement consommées (segments
     et jetons), matériel et temps → /kaggle/working/.

Entrées montées (internet coupé) :
  - jeu privé `karolin-text-v0` : train/val/test.jsonl, probes_{train,eval}.jsonl, MANIFEST.json ;
  - modèle de base (Kaggle Models) : dossier contenant config.json + poids safetensors.
Paramètres par variables d'environnement (KAROLIN_*) ; KAROLIN_SMOKE=1 = test fumée CPU (petit
modèle, quelques pas, sans quantification) pour valider le code avant toute heure d'accélérateur.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
DATA = Path(os.environ.get("KAROLIN_DATA", "/kaggle/input/karolin-text-v0"))
BASE = os.environ.get("KAROLIN_BASE", "")                     # dossier du modèle ; vide = recherche dans /kaggle/input
BUDGET_H = float(os.environ.get("KAROLIN_BUDGET_H", "0.05" if SMOKE else "2.5"))   # GPU : 2,5 h (quota hebdomadaire 6 h)
SEQ = int(os.environ.get("KAROLIN_SEQ", "256" if SMOKE else "1024"))
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "8" if SMOKE else "32"))
N_VAL = int(os.environ.get("KAROLIN_N_VAL", "8" if SMOKE else "200"))
N_PROBES = int(os.environ.get("KAROLIN_N_PROBES", "12" if SMOKE else "450"))     # sondes tenues à l'écart
N_SEEN = int(os.environ.get("KAROLIN_N_SEEN", "4" if SMOKE else "150"))          # sondes déjà vues en SFT
GEN_BATCH = int(os.environ.get("KAROLIN_GEN_BATCH", "4" if SMOKE else "16"))
SFT_BATCH = int(os.environ.get("KAROLIN_SFT_BATCH", "4" if SMOKE else "16"))
CARD_EPOCHS = int(os.environ.get("KAROLIN_CARD_EPOCHS", "2"))
CARD_SHARE = float(os.environ.get("KAROLIN_CARD_SHARE", "0.5"))
MAX_NEW = 32
EXPECT_GPUS = int(os.environ.get("KAROLIN_EXPECT_GPUS", "0" if SMOKE else "1"))
SEED = 1364
ABSTAIN = "La notice Karolin ne l'indique pas."
LOG = WORK / "l1_log.jsonl"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []


def find_data() -> Path:
    """Dossier du jeu monté : KAROLIN_DATA, sinon le dossier de /kaggle/input dont MANIFEST.json déclare
    `karolin-text-v0` (le chemin de montage Kaggle a varié selon les versions de l'image)."""
    if (DATA / "MANIFEST.json").exists():
        return DATA
    for m in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True):
        try:
            if json.loads(Path(m).read_text()).get("dataset") == "karolin-text-v0":
                return Path(m).parent
        except (OSError, json.JSONDecodeError):
            continue
    raise SystemExit("jeu karolin-text-v0 introuvable dans /kaggle/input")


def find_base() -> str:
    if BASE:
        return BASE
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors"))})
    if not cands:
        raise SystemExit("modèle de base introuvable dans /kaggle/input (entrée Kaggle Models non montée)")
    return cands[0]


def hardware() -> dict:
    hw = {"cuda": torch.cuda.is_available(), "gpus": []}
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        hw["gpus"].append({"name": p.name, "mem_gb": round(p.total_memory / 2**30, 1), "cc": f"{p.major}.{p.minor}"})
    hw["torch"] = torch.__version__
    return hw


def load(base: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if torch.cuda.is_available() and not SMOKE:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)   # T4 : pas de bf16
        kw["device_map"] = {"": 0}                 # v0 : un seul T4 (référence) ; DDP 2×T4 = étape suivante
        kw["torch_dtype"] = torch.float16
    else:
        kw["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    return tok, model


def add_lora(model):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        # prepare_… passe tout le non-quantifié en fp32 ; les embeddings d'entrée (152 k × 4096, non
        # entraînés) reviennent en fp16 : ≈ 1,2 Go libérés sur un T4 de 15 Go. lm_head reste en fp32.
        model.get_input_embeddings().to(torch.float16)
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = [t for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") if t in names]
    cfg = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return model, {"targets": targets, "r": LORA_R, "trainable": n_tr, "total": n_all}


def dev(model):
    return next(p.device for p in model.parameters())


# ---------------------------------------------------------------- évaluation
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


@torch.no_grad()
def perplexity(model, tok, segs: list[dict]) -> float:
    model.eval()
    nll, n = 0.0, 0
    for s in segs:
        ids = tok(s["text"], return_tensors="pt", truncation=True, max_length=SEQ)["input_ids"].to(dev(model))
        if ids.shape[1] < 8:
            continue
        out = model(input_ids=ids, labels=ids)
        k = ids.shape[1] - 1
        nll += float(out.loss) * k
        n += k
    return math.exp(nll / n) if n else float("nan")


def prompt(q: str) -> str:
    return f"Question : {q}\nRéponse :"


@torch.no_grad()
def generate_answers(model, tok, questions: list[str]) -> list[str]:
    """Décodage glouton par lots (remplissage à gauche) ; première ligne de la réponse."""
    model.eval()
    side, tok.padding_side = tok.padding_side, "left"
    use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    outs = []
    for i in range(0, len(questions), GEN_BATCH):
        enc = tok([prompt(q) for q in questions[i:i + GEN_BATCH]], return_tensors="pt", padding=True).to(dev(model))
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).split("\n")[0].strip())
    tok.padding_side, model.config.use_cache = side, use_cache
    return outs


def probe_eval(model, tok, probes: list[dict]) -> dict:
    res = {"n": 0, "answerable": 0, "exact": 0, "unanswerable": 0, "abstained": 0, "invented": 0,
           "false_abstention": 0, "examples": [], "by_field": {}}
    answers = generate_answers(model, tok, [p["question"] for p in probes])
    for p, ans in zip(probes, answers):
        abst = "ne l indique pas" in norm(ans)
        bf = res["by_field"].setdefault(p["field"], {"n": 0, "ok": 0})
        bf["n"] += 1
        res["n"] += 1
        if p["answerable"]:
            res["answerable"] += 1
            ok = norm(ans) == norm(p["answer"]) or (len(norm(p["answer"])) > 3 and norm(p["answer"]) in norm(ans))
            res["exact"] += ok
            res["false_abstention"] += abst
            bf["ok"] += ok
        else:
            res["unanswerable"] += 1
            res["abstained"] += abst
            res["invented"] += (not abst) and bool(ans)
            bf["ok"] += abst
        if len(res["examples"]) < 10:
            res["examples"].append({"q": p["question"], "attendu": p["answer"], "obtenu": ans})
    a, u = max(1, res["answerable"]), max(1, res["unanswerable"])
    res |= {"exact_rate": round(res["exact"] / a, 4), "abstention_rate": round(res["abstained"] / u, 4),
            "invention_rate": round(res["invented"] / u, 4), "false_abstention_rate": round(res["false_abstention"] / a, 4)}
    return res


def evaluate(model, tok, val, probes, seen, tag) -> dict:
    t = time.time()
    r = {"val_perplexity": round(perplexity(model, tok, val), 3), "probes": probe_eval(model, tok, probes),
         "probes_seen": probe_eval(model, tok, seen)}
    r["seconds"] = round(time.time() - t, 1)
    log(event=f"eval_{tag}", val_perplexity=r["val_perplexity"], seconds=r["seconds"],
        probes={k: v for k, v in r["probes"].items() if k not in ("examples", "by_field")},
        probes_seen={k: v for k, v in r["probes_seen"].items() if k not in ("examples", "by_field")})
    return r


# ---------------------------------------------------------------- données
def ordered_train(train: list[dict]) -> list[dict]:
    rnd = random.Random(SEED)
    tiers: dict[int, list] = {}
    for r in train:
        tiers.setdefault(int(r.get("priority", 1)), []).append(r)
    out = []
    for k in sorted(tiers):
        rnd.shuffle(tiers[k])
        out += tiers[k]
    return out


def cpt_stream(train: list[dict]):
    """Fiches (palier 0) répétées CARD_EPOCHS fois, mélangées à chaque passe, entrelacées avec la
    littérature ordonnée par priorité : on puise dans le flux dont la part de mots est sous sa cible."""
    rnd = random.Random(SEED + 1)
    cards = [r for r in train if int(r.get("priority", 1)) == 0]
    lit = ordered_train([r for r in train if int(r.get("priority", 1)) != 0])
    card_stream = []
    for _ in range(CARD_EPOCHS):
        e = cards[:]
        rnd.shuffle(e)
        card_stream += e
    ci = li = 0
    wc = wl = 0
    while ci < len(card_stream) or li < len(lit):
        take_card = ci < len(card_stream) and (li >= len(lit) or wc <= CARD_SHARE * (wc + wl))
        r = card_stream[ci] if take_card else lit[li]
        n = len(r["text"].split())
        if take_card:
            ci, wc = ci + 1, wc + n
        else:
            li, wl = li + 1, wl + n
        yield r


def packed_batches(tok, segs, seq):
    """Empaquetage : jetons concaténés (séparés par EOS) découpés en blocs de `seq`."""
    buf, used = [], []
    for s in segs:
        buf += tok(s["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        used.append(s["id"])
        while len(buf) >= seq:
            yield torch.tensor([buf[:seq]]), used
            buf, used = buf[seq:], []


def sft_examples(tok, probes):
    """Lots de SFT_BATCH questions, remplissage à droite ; perte sur la réponse seulement."""
    for i in range(0, len(probes), SFT_BATCH):
        rows = []
        for p in probes[i:i + SFT_BATCH]:
            a = tok(prompt(p["question"]), add_special_tokens=False)["input_ids"]
            b = tok(" " + p["answer"] + "\n", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            rows.append((a + b, [-100] * len(a) + b))
        L = max(len(x) for x, _ in rows)
        ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in rows])
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in rows])
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in rows])
        yield ids, lab, att


# ---------------------------------------------------------------- entraînement
def train_phase(model, tok, batches, budget_s, lr, name, accum=8):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    # fp16 sur T4 : mise à l'échelle de la perte (pas d'arrondi à zéro des gradients ; pas sauté si inf/NaN)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available() and not SMOKE)
    skipped = 0
    t0, step, micro, tokens, consumed = time.time(), 0, 0, 0, set()
    last_seg = None
    run = 0.0
    for item in batches:
        if name == "cpt":
            ids, used = item
            labels, att = ids, None
            consumed.update(used)
        else:
            ids, labels, att = item
        ids, labels = ids.to(dev(model)), labels.to(dev(model))
        att = att.to(dev(model)) if att is not None else None
        loss = model(input_ids=ids, labels=labels, attention_mask=att).loss / accum
        scaler.scale(loss).backward()
        run += float(loss.detach()) * accum
        tokens += int(att.sum()) if att is not None else ids.numel()
        micro += 1
        if name == "cpt" and used:
            last_seg = used[-1]
        if micro % accum == 0:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gn):
                skipped += 1
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            el = time.time() - t0
            if step % 10 == 0 or step == 1:
                log(event=f"{name}_step", step=step, loss=round(run / accum, 4), tokens=tokens,
                    tok_per_s=round(tokens / el, 1))
            run = 0.0
            if el > budget_s:
                break
    return {"steps": step, "micro_batches": micro, "tokens": tokens, "seconds": round(time.time() - t0, 1),
            "segments_consumed": len(consumed), "last_segment": last_seg, "steps_non_finite_grad": skipped}


def ensure_deps() -> dict:
    """peft et bitsandbytes : installés par pip seulement s'ils manquent à l'image Kaggle (seul usage
    d'internet déclaré dans PREFLIGHT.json) ; vérifiés avant tout chargement de modèle."""
    import importlib
    import subprocess
    need = ["peft"] + ([] if SMOKE else ["bitsandbytes"])
    vers = {}
    for m in need:
        try:
            vers[m] = importlib.import_module(m).__version__
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", m], check=False)
            vers[m] = importlib.import_module(m).__version__ + " (installé par pip)"
    import transformers
    vers["transformers"] = transformers.__version__
    return vers


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    hw = hardware()
    hw["packages"] = ensure_deps()
    log(event="hardware", smoke=SMOKE, **hw)
    if len(hw["gpus"]) < EXPECT_GPUS:
        log(event="abort", reason=f"{len(hw['gpus'])} GPU visibles, {EXPECT_GPUS} attendus")
        sys.exit(2)
    data = find_data()
    man = json.loads((data / "MANIFEST.json").read_text())
    train, val = jl(data / "train.jsonl"), jl(data / "val.jsonl")
    probes_tr, probes_ev = jl(data / "probes_train.jsonl"), jl(data / "probes_eval.jsonl")
    rnd = random.Random(SEED)
    val_s = rnd.sample(val, min(N_VAL, len(val)))
    held = [p for p in probes_ev if not p.get("seen")]
    seen = [p for p in probes_ev if p.get("seen")]
    ev_s = rnd.sample(held, min(N_PROBES, len(held)))
    seen_s = rnd.sample(seen, min(N_SEEN, len(seen)))
    if SMOKE:
        train, probes_tr = ordered_train(train)[:60], probes_tr[:40]
    base = find_base()
    log(event="data", base=base, data_dir=str(data), dataset=man.get("dataset"), db_sha256=man.get("db_sha256"), train=len(train),
        val_eval=len(val_s), probes_train=len(probes_tr), probes_eval=len(ev_s), probes_seen=len(seen_s),
        card_epochs=CARD_EPOCHS, card_share=CARD_SHARE)
    tok, model = load(base)
    before = evaluate(model, tok, val_s, ev_s, seen_s, "avant")
    model, lora = add_lora(model)
    log(event="lora", **lora)
    # budget restant : on réserve l'évaluation APRÈS (≈ durée de l'AVANT) et l'enregistrement
    remaining = BUDGET_H * 3600 - (time.time() - T0) - 1.1 * before["seconds"] - (30 if SMOKE else 300)
    if remaining <= 0:
        log(event="abort", reason="budget épuisé par l'évaluation AVANT", remaining_s=round(remaining))
        sys.exit(3)
    t_cpt = time.time()
    seq = SEQ
    try:
        cpt = train_phase(model, tok, packed_batches(tok, cpt_stream(train), seq), 0.78 * remaining, 1e-4, "cpt",
                          accum=2 if SMOKE else 8)
    except torch.cuda.OutOfMemoryError:
        seq = SEQ // 2                       # repli consigné : séquences deux fois plus courtes, même budget
        log(event="oom", phase="cpt", retry_seq=seq)
        torch.cuda.empty_cache()
        left = 0.78 * remaining - (time.time() - t_cpt)
        cpt = train_phase(model, tok, packed_batches(tok, cpt_stream(train), seq), left, 1e-4, "cpt",
                          accum=2 if SMOKE else 16)
    cpt["seq"] = seq
    model.save_pretrained(WORK / "l1_adapter_cpt")          # point de reprise si la suite échoue
    (WORK / "l1_partial.json").write_text(json.dumps({"before": before, "cpt": cpt}, ensure_ascii=False, indent=1))
    sft = train_phase(model, tok, sft_examples(tok, rnd.sample(probes_tr, len(probes_tr))), 0.22 * remaining, 5e-5,
                      "sft", accum=1 if SMOKE else 2)
    after = evaluate(model, tok, val_s, ev_s, seen_s, "après")
    model.save_pretrained(WORK / "l1_adapter")
    tok.save_pretrained(WORK / "l1_adapter")
    keys = ("exact_rate", "abstention_rate", "invention_rate", "false_abstention_rate")
    gain = {"val_perplexity": round(after["val_perplexity"] - before["val_perplexity"], 3),
            "held_out": {k: round(after["probes"][k] - before["probes"][k], 4) for k in keys},
            "seen": {k: round(after["probes_seen"][k] - before["probes_seen"][k], 4) for k in keys}}
    res = {"base": base, "hardware": hw, "smoke": SMOKE, "budget_h": BUDGET_H, "seq": SEQ, "lora": lora,
           "dataset": {k: man.get(k) for k in ("dataset", "db_sha256", "tokenizer", "files")},
           "before": before, "after": after, "gain_after_minus_before": gain, "cpt": cpt, "sft": sft,
           "elapsed_s": round(time.time() - T0, 1)}
    (WORK / "l1_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", gain=gain, cpt=cpt, sft=sft)


T0 = time.time()
if __name__ == "__main__":
    main()
