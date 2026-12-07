"""KAROLIN L1 — rechargement de l'adaptateur dans un environnement propre (cahier §25, continuation §17).

But : montrer que l'adaptateur publié n'a besoin que de fichiers déclarés et vérifiés, et qu'il
redonne le comportement mesuré. Le test tourne dans un conteneur Kaggle neuf, **sur CPU**, sans
quota d'accélérateur et sans internet.

Étapes :
  1. Contrôle SHA-256 de chaque fichier de l'adaptateur et du module `l1_text.py` contre
     ADAPTER_MANIFEST.json. Arrêt au moindre écart.
  2. Chargement du modèle de base (Qwen3-8B, Kaggle Models) en bf16 sur CPU, puis de l'adaptateur.
  3. Même tirage des sondes tenues à l'écart que le noyau d'entraînement. Le code de génération et de
     notation est celui de `l1_text.py`, importé tel quel (graine 1364, invite, décodage glouton,
     normalisation).
  4. Comparaison :
     (a) réponse identique, à la normalisation près, pour les 10 sondes dont la sortie GPU est
         consignée ;
     (b) exactitude et abstention sur les N premières sondes du même tirage.
     L'entraînement a quantifié la base en NF4 sur GPU ; ici elle est en bf16 sur CPU. Un écart de
     quelques réponses est attendu et déclaré, jamais masqué.

Entrées montées : modèle `qwen-lm/qwen-3/transformers/8b/1`, jeu `karolin-text-v0` (sondes), jeu privé
`karolin-l1-adapter-v1` (adaptateur, l1_text.py, résultats GPU, ADAPTER_MANIFEST.json).
KAROLIN_SMOKE=1 : test CPU local avec un petit modèle et un adaptateur de même forme.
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

os.environ.setdefault("KAROLIN_GEN_BATCH", "8")       # avant l'import de l1_text (lu à l'import)
import torch  # noqa: E402

SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
N_CHECK = int(os.environ.get("KAROLIN_N_CHECK", "8" if SMOKE else "48"))
T0 = time.time()
OUT = WORK / "l1_reload_results.json"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_adapter_root() -> Path:
    env = os.environ.get("KAROLIN_ADAPTER")
    if env:
        return Path(env)
    for m in glob.glob("/kaggle/input/**/ADAPTER_MANIFEST.json", recursive=True):
        return Path(m).parent
    raise SystemExit("jeu karolin-l1-adapter-v1 introuvable (ADAPTER_MANIFEST.json absent)")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    root = find_adapter_root()
    man = json.loads((root / "ADAPTER_MANIFEST.json").read_text())
    bad = {f: s for f, s in man["files"].items() if sha(root / f) != s}
    if bad:
        raise SystemExit(f"empreintes différentes du manifeste : {sorted(bad)}")
    log(event="sha256", files=len(man["files"]), ok=True, manifest=man.get("source"))
    spec = importlib.util.spec_from_file_location("l1_text", root / "l1_text.py")
    L = importlib.util.module_from_spec(spec)
    sys.modules["l1_text"] = L
    smoke_env = os.environ.pop("KAROLIN_SMOKE", None)      # l1_text doit garder les tailles de tirage du vrai noyau
    try:
        spec.loader.exec_module(L)
    finally:
        if smoke_env is not None:
            os.environ["KAROLIN_SMOKE"] = smoke_env
    L.T0 = T0                                              # l1_text.log lit cette variable globale
    import random
    data = L.find_data()
    val = L.jl(data / "val.jsonl")
    probes_ev = L.jl(data / "probes_eval.jsonl")
    rnd = random.Random(L.SEED)                            # même suite de tirages que l1_text.main
    rnd.sample(val, min(L.N_VAL, len(val)))
    held = [p for p in probes_ev if not p.get("seen")]
    ev_s = rnd.sample(held, min(L.N_PROBES, len(held)))
    gpu = json.loads((root / "l1_results.json").read_text())
    recorded = gpu["after"]["probes"]["examples"]
    if [e["q"] for e in recorded] != [p["question"] for p in ev_s[:len(recorded)]]:
        raise SystemExit("le tirage des sondes ne reproduit pas celui du noyau d'entraînement")
    log(event="probes", held_out=len(held), sample=len(ev_s), recorded=len(recorded), check=N_CHECK)

    base = os.environ.get("KAROLIN_BASE") or L.find_base()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # L'image CPU de Kaggle embarque torchao 0.10, que PEFT refuse (« versions above 0.16 ») dès qu'il
    # teste sa présence, même sans quantification. torchao ne sert à rien ici (bf16, CPU) : déclaré absent.
    import peft.import_utils as _piu
    _piu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _pt
        _pt.is_torchao_available = lambda: False
    except ImportError:
        pass
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32 if SMOKE else torch.bfloat16,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(root))       # adaptateur à plat à la racine du jeu
    model.eval()
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    log(event="loaded", base=base, lora_params=n_lora, seconds=round(time.time() - t, 1),
        threads=torch.get_num_threads())

    t = time.time()
    qs = [p["question"] for p in ev_s[:max(N_CHECK, len(recorded))]]
    answers = L.generate_answers(model, tok, qs)
    gen_s = round(time.time() - t, 1)
    same = [L.norm(a) == L.norm(e["obtenu"]) for a, e in zip(answers, recorded)]
    sub = ev_s[:N_CHECK]
    res = {"n": 0, "answerable": 0, "exact": 0, "unanswerable": 0, "abstained": 0}
    for p, a in zip(sub, answers):
        res["n"] += 1
        abst = "ne l indique pas" in L.norm(a)
        if p["answerable"]:
            res["answerable"] += 1
            res["exact"] += L.norm(a) == L.norm(p["answer"]) or (len(L.norm(p["answer"])) > 3 and L.norm(p["answer"]) in L.norm(a))
        else:
            res["unanswerable"] += 1
            res["abstained"] += abst
    out = {"smoke": SMOKE, "base": base, "dtype": "float32" if SMOKE else "bfloat16", "device": "cpu",
           "adapter_manifest": man, "lora_params": n_lora,
           "recorded_examples": {"n": len(recorded), "identical": int(sum(same)),
                                 "pairs": [{"q": e["q"], "gpu_nf4": e["obtenu"], "cpu_bf16": a, "identical": s}
                                           for e, a, s in zip(recorded, answers, same)]},
           "first_n": {**res, "exact_rate": round(res["exact"] / max(1, res["answerable"]), 4),
                       "abstention_rate": round(res["abstained"] / max(1, res["unanswerable"]), 4)},
           "gpu_run_held_out": {k: gpu["after"]["probes"][k] for k in ("n", "exact_rate", "abstention_rate")},
           "generation_seconds": gen_s, "elapsed_s": round(time.time() - T0, 1)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(event="done", identical=f"{sum(same)}/{len(recorded)}", first_n=out["first_n"], elapsed_s=out["elapsed_s"])


if __name__ == "__main__":
    main()
