"""KAROLIN L2 — rechargement de l'adaptateur hors TPU, dans un environnement propre (cahier §25).

But : montrer que le modèle entraîné sur TPU (KerasHub/JAX) est OPÉRATIONNEL avec les outils courants
(transformers + PEFT), sur CPU, sans quota d'accélérateur, et qu'il redonne le comportement mesuré.

Étapes :
  1. Contrôle SHA-256 des fichiers du jeu `karolin-l2-adapter-v1` (poids LoRA KerasHub, l2_train.py,
     l2_export.py, résultats TPU) contre ADAPTER_MANIFEST.json ; arrêt au moindre écart.
  2. Conversion exacte LoRA KerasHub → PEFT (`l2_export.py`, vérifiée par égalité des logits sur Qwen3-0.6B).
  3. Chargement du modèle de base (Kaggle Models, bf16, CPU) puis de l'adaptateur.
  4. Même tirage des questions tenues à l'écart que l'entraînement (`eval_sample`, graine 1364) et même
     notation (`score`), importés de l2_train.py tels quels ; décodage glouton, première ligne.
  5. Comparaison : (a) réponses identiques, à la normalisation près, aux exemples consignés par le noyau TPU ;
     (b) exactitude et taux d'invention sur les N premières questions du tirage. Le TPU calcule en bf16 avec
     KerasHub, ici transformers en bf16 sur CPU : un écart de quelques réponses est attendu et déclaré.
  6. (KAROLIN_INT8=1, défaut) Version de service pour machine de 15 Go : LoRA fusionné et poids int8
     (`int8.py`, PyTorch seul), écrite dans WORK/l2_int8 ; mêmes questions, réponses comparées à celles de
     transformers bf16 + PEFT. C'est ce dossier que `karolin.inference.reader` charge (KAROLIN_L2_DIR).

KAROLIN_SMOKE=1 : test local (Qwen3-0.6B, LoRA du test fumée de l2_train).
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
ADAPTER = os.environ.get("KAROLIN_ADAPTER", "")      # dossier du jeu karolin-l2-adapter-v1
SFT = os.environ.get("KAROLIN_SFT", "")              # dossier du jeu karolin-grounded-sft-v2
BASE = os.environ.get("KAROLIN_BASE", "")
N_CHECK = int(os.environ.get("KAROLIN_N_CHECK", "9" if SMOKE else "64"))
GEN_BATCH = int(os.environ.get("KAROLIN_GEN_BATCH", "4" if SMOKE else "8"))
INT8 = os.environ.get("KAROLIN_INT8", "1") == "1"
T0 = time.time()
L2 = None                                                  # module l2_train du jeu de l'adaptateur


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def find(name: str, env: str) -> Path:
    if env:
        return Path(env)
    for m in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True) + \
            glob.glob("/kaggle/input/**/ADAPTER_MANIFEST.json", recursive=True):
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
                    if glob.glob(str(Path(c).parent / "*.safetensors")) and "adapter" not in c})
    if not cands:
        raise SystemExit("modèle de base introuvable (entrée Kaggle Models non montée)")
    return cands[0]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def answers(model, tok, items, total):
    """Décodage glouton, première ligne ; chaque question garde sa limite totale (invite + réponse), comme KerasHub."""
    import torch
    outs = []
    wrap = getattr(L2, "chat", lambda p: p)                 # gabarit de conversation de l'entraînement (v3)
    for i in range(0, len(items), GEN_BATCH):
        chunk = [wrap(it["prompt"]) for it in items[i:i + GEN_BATCH]]
        lens = [len(tok(c)["input_ids"]) for c in chunk]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max(1, max(total - n for n in lens)), do_sample=False,
                                 pad_token_id=tok.pad_token_id, stop_strings=["\n", "<|im_end|>"], tokenizer=tok)
        new = gen[:, enc["input_ids"].shape[1]:]
        for row, n in zip(new, lens):
            text = tok.decode(row[:max(0, total - n)], skip_special_tokens=True)
            outs.append(text.split("\n")[0].strip())
        log(event="progress", done=len(outs), of=len(items))
    return outs


def torchao_guard() -> bool:
    """Image Kaggle CPU (2026-12-09) : torchao 0.10 préinstallé ; la version de PEFT de l'image exige torchao ≥ 0.16 et
    lève ImportError au chargement de tout adaptateur LoRA (les versions récentes ne font qu'avertir). torchao ne sert
    pas ici (ni quantification torchao, ni LoRA sur couches torchao) : sa prise en charge est désactivée dans PEFT."""
    try:
        import importlib.metadata as md
        from packaging import version
        if version.parse(md.version("torchao")) >= version.parse("0.16.0"):
            return False
    except Exception:                                        # torchao absent ou version illisible : rien à faire
        return False
    import peft.import_utils as iu
    iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as t
        t.is_torchao_available = lambda: False
    except ImportError:
        pass
    return True


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    WORK.mkdir(parents=True, exist_ok=True)
    ad = find("karolin-l2-adapter-v1", ADAPTER)
    man = json.loads((ad / "ADAPTER_MANIFEST.json").read_text())
    for f, h in man["files"].items():
        got = hashlib.sha256((ad / f).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"{f} : sha256 {got[:12]}… différent du manifeste {h[:12]}…")
    log(event="manifest_ok", files=len(man["files"]))
    os.environ["KAROLIN_WORK"] = str(WORK)                       # l2_train écrit son journal sous WORK
    global L2
    l2 = L2 = load_module(ad / "l2_train.py", "l2_train")
    ex = load_module(ad / "l2_export.py", "l2_export")
    tpu = json.loads((ad / "l2_results.json").read_text())
    base = find_base()
    peft_dir = WORK / "peft_adapter"
    conv = ex.export(ad / man["lora_file"], Path(base) / "config.json", peft_dir, base_name=man.get("base", "Qwen/Qwen3-8B"))
    log(event="converted", ranks=conv["rangs_peft"], sha=conv["fichiers"])
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float32 if SMOKE else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    if torchao_guard():
        log(event="torchao_desactive", raison="torchao < 0.16 dans l'image : prise en charge PEFT désactivée")
    model = PeftModel.from_pretrained(model, str(peft_dir)).eval()
    torch.set_num_threads(os.cpu_count() or 4)
    log(event="model_loaded", base=base, dtype=str(dtype))
    sft = find(os.environ.get("KAROLIN_SFT_NAME", "karolin-grounded-sft-v3"), SFT)
    pool = l2.eval_sample(sft / "eval.jsonl", int(tpu["eval_n"]))
    kinds = sorted({it["kind"] for it in pool})                  # sous-tirage réparti sur TOUTES les formes
    per = max(1, -(-N_CHECK // max(1, len(kinds))))
    items = [it for k in kinds for it in [x for x in pool if x["kind"] == k][:per]]
    # même budget que KerasHub dans l2_train : longueur totale (invite + réponse) ≤ sft_seq + max_new, par question
    total = int(tpu.get("sft_seq", 512)) + int(os.environ.get("KAROLIN_MAX_NEW", "8" if SMOKE else "120"))
    outs = answers(model, tok, items, total)
    scores = [l2.score(it, a) for it, a in zip(items, outs)]
    tpu_ex = tpu["after"]["examples"]
    tpu_by = {(e["kind"], e["attendu"]): e["obtenu"] for e in tpu_ex}     # exemples TPU retrouvés par question
    same = [l2.fold(a) == l2.fold(tpu_by[(it["kind"], it["answer"])]) for it, a in zip(items, outs)
            if (it["kind"], it["answer"]) in tpu_by]

    def unanswerable(it):
        return bool(it.get("unanswerable", it["kind"] in l2.UNANSWERABLE))
    unans = [s for it, s in zip(items, scores) if unanswerable(it)]
    res = {"base": base, "dtype": str(dtype), "n_check": len(items),
           "identiques_aux_exemples_tpu": {"n": len(same), "identiques": sum(same)},
           "exactitude": round(sum(s["ok"] for s in scores) / max(1, len(scores)), 4),
           "invention_sans_reponse": round(sum(s["invention"] for s in unans) / max(1, len(unans)), 4),
           "tpu_apres": {k: tpu["after"].get(k) for k in ("n", "accuracy", "invention_rate_unanswerable")},
           "exemples": [{"kind": it["kind"], "attendu": it["answer"], "obtenu_cpu": a,
                         "obtenu_tpu": tpu_by.get((it["kind"], it["answer"]))}
                        for k, (it, a) in enumerate(zip(items, outs)) if k < 16],
           "conversion": {"rangs_peft": conv["rangs_peft"], "source_sha256": conv["source_sha256"]},
           "elapsed_s": round(time.time() - T0, 1)}
    if INT8:
        import gc
        del model
        gc.collect()
        q8 = load_module(ad / "int8.py", "karolin_int8")
        t1 = time.time()
        man8 = q8.build(base, str(WORK / "l2_int8"), str(ad / man["lora_file"]))
        log(event="int8_built", octets=man8["octets"], comptes=man8["comptes"], s=round(time.time() - t1, 1))
        m8, tok8 = q8.load(str(WORK / "l2_int8"))
        t1 = time.time()
        outs8 = answers(m8, tok8, items, total)
        scores8 = [l2.score(it, a) for it, a in zip(items, outs8)]
        res["int8"] = {"dossier": "l2_int8", "octets": man8["octets"], "lora_sha256": man8["lora"]["sha256"],
                       "identiques_a_bf16_peft": sum(l2.fold(a) == l2.fold(b) for a, b in zip(outs8, outs)),
                       "n": len(items),
                       "exactitude": round(sum(s["ok"] for s in scores8) / max(1, len(scores8)), 4),
                       "invention_sans_reponse": round(sum(s["invention"] for it, s in zip(items, scores8)
                                                           if unanswerable(it)) /
                                                       max(1, len(unans)), 4),
                       "generation_s": round(time.time() - t1, 1),
                       "differences": [{"bf16": b, "int8": a} for a, b in zip(outs8, outs) if l2.fold(a) != l2.fold(b)][:12]}
        res["elapsed_s"] = round(time.time() - T0, 1)
    with (WORK / "l2_reload_answers.jsonl").open("w", encoding="utf-8") as fh:   # sorties brutes : barrière hors noyau
        for k, (it, a) in enumerate(zip(items, outs)):
            fh.write(json.dumps({"id": it.get("id"), "kind": it["kind"], "bf16_peft": a,
                                 "int8": outs8[k] if INT8 else None}, ensure_ascii=False) + "\n")
    (WORK / "l2_reload_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    log(event="done", **{k: v for k, v in res.items() if k not in ("exemples",)})


if __name__ == "__main__":
    main()
