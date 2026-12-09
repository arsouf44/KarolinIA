"""Poser soi-même ses questions au système KAROLIN (modèle L2 int8 + barrière + mémoire exacte), sur CPU.

    python -m karolin.inference.ask                       # questions au clavier (ligne vide ou « q » pour sortir)
    python -m karolin.inference.ask "Le sceau de Charles III le Simple"
    python -m karolin.inference.ask --sans-modele "monogramme de Charles le Chauve"   # mémoire exacte seule, instantané
    python -m karolin.inference.ask --brut "…"            # sortie brute du modèle seule, NON VÉRIFIÉE
    python -m karolin.inference.ask --preuve passage.txt "Que dit ce passage du sceau ?"   # brut, NON VÉRIFIÉ

Par défaut (`karolin.inference.free`) : la question est comprise (souverain, témoin, n° Douët d'Arcq, ce qui est
demandé), reposée au modèle sous la forme de son entraînement, et sa réponse ne sort que si la barrière
universelle recalcule dans la base chacune de ses affirmations porteuses ; sinon la mémoire exacte répond, avec sa
source, ou l'abstention motivée. La sortie brute du modèle et le verdict de la barrière sont affichés à côté.
Dossier du modèle : --model ou la variable KAROLIN_L2_DIR (dossier int8 avec QUANT_MANIFEST.json).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# instructions mot pour mot celles des jeux d'entraînement
from karolin.training.grounded_sft import SYSTEM as EVIDENCE  # noqa: E402
from karolin.training.sft_v3 import SYSTEM_CB as MEMORY  # noqa: E402


def build_prompt(question: str, preuve: str | None = None) -> str:
    q = question.strip()
    if preuve:
        return f"{EVIDENCE}\n\nPreuve :\n{preuve.strip()}\n\nQuestion : {q}\nRéponse :"
    return f"{MEMORY}\n\nQuestion : {q}\nRéponse :"


def generate(prompt: str, model, tok, max_new: int = 300) -> str:
    import torch
    from karolin.inference.reader import chat
    enc = tok(chat(prompt), return_tensors="pt")
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                           stop_strings=["\n", "<|im_end|>"], tokenizer=tok)
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip()


def raw(question: str, model, tok, preuve: str | None = None, max_new: int = 300) -> str:
    t0 = time.time()
    out = generate(build_prompt(question, preuve), model, tok, max_new)
    return f"\nmodèle brut ({time.time() - t0:.1f} s, NON VÉRIFIÉ) : {out}\n"


def verified(question: str, model=None, tok=None, max_new: int = 300) -> str:
    from karolin.inference.free import answer, show
    ask_model = (lambda p: generate(p, model, tok, max_new)) if model is not None else None
    t0 = time.time()
    res = answer(question, ask_model)
    return f"\n{show(res)}\n({time.time() - t0:.1f} s)\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", help="dossier int8 (sinon KAROLIN_L2_DIR)")
    ap.add_argument("--sans-modele", action="store_true", help="mémoire exacte seule (sans charger le modèle)")
    ap.add_argument("--brut", action="store_true", help="sortie brute du modèle seule, non vérifiée")
    ap.add_argument("--preuve", help="fichier texte montré au modèle comme preuve (sortie brute, non vérifiée)")
    ap.add_argument("--max-new", type=int, default=300)
    a = ap.parse_args(argv)
    model = tok = None
    if not a.sans_modele:
        from karolin.inference.reader import MODEL_ENV, model_dir
        d = model_dir(a.model)
        if d is None:
            sys.exit(f"Modèle introuvable : donner --model ou la variable {MODEL_ENV} (dossier avec QUANT_MANIFEST.json), "
                     "ou --sans-modele pour la mémoire exacte seule.")
        from karolin.inference.int8 import load
        print(f"Chargement du modèle ({d})…", flush=True)
        t0 = time.time()
        model, tok = load(d)
        print(f"Prêt en {time.time() - t0:.0f} s.", flush=True)
    preuve = Path(a.preuve).read_text(encoding="utf-8") if a.preuve else None

    def one(q: str) -> str:
        if (a.brut or preuve) and model is not None:
            return raw(q, model, tok, preuve, a.max_new)
        return verified(q, model, tok, a.max_new)

    if a.question:
        print(one(" ".join(a.question)))
        return
    while True:
        try:
            q = input("Question : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        print(one(q))


if __name__ == "__main__":
    main()
