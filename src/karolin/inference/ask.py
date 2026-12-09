"""Poser soi-même des questions libres au modèle L2 (int8, CPU), dans le gabarit exact de son entraînement.

    python -m karolin.inference.ask                       # questions au clavier (ligne vide ou « q » pour sortir)
    python -m karolin.inference.ask "De mémoire, quels types de sceaux de Raoul inventorie Douët d'Arcq ?"
    python -m karolin.inference.ask --preuve passage.txt "Que dit ce passage du sceau ?"

Chaque réponse affiche :
- « modèle » : la sortie brute de L2 (décodage glouton, comme à l'évaluation). Une question libre n'a pas
  d'identifiants que la barrière universelle saurait recalculer : cette sortie n'est PAS vérifiée ;
- « règles vérifiées » : la réponse des règles KAROLIN (vérificateur V1–V6) quand elles traitent la question.
Le modèle s'attend aux tournures de son entraînement (« De mémoire, … », « Récite les types de sceaux de … »,
« quelles études évoquent le monogramme de … ? Donne les pages. ») ; d'autres tournures sont permises.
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


def rules(question: str) -> str | None:
    try:
        from karolin.inference.grounded import answer
        r = answer(question)
    except Exception as e:  # la base absente ne doit pas empêcher d'interroger le modèle
        return f"(règles indisponibles : {e})"
    if r.get("status") == "question_non_prise_en_charge":
        return None
    return r.get("answer")


def ask(question: str, model, tok, preuve: str | None = None, max_new: int = 300) -> dict:
    t0 = time.time()
    raw = generate(build_prompt(question, preuve), model, tok, max_new)
    return {"question": question, "modele": raw, "secondes": round(time.time() - t0, 1),
            "regles_verifiees": None if preuve else rules(question)}


def show(r: dict) -> None:
    print(f"\nmodèle ({r['secondes']} s, non vérifié) : {r['modele']}")
    if r["regles_verifiees"]:
        print(f"règles vérifiées : {r['regles_verifiees']}")
    print()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", help="dossier int8 (sinon KAROLIN_L2_DIR)")
    ap.add_argument("--preuve", help="fichier texte montré au modèle comme preuve")
    ap.add_argument("--max-new", type=int, default=300)
    a = ap.parse_args(argv)
    from karolin.inference.reader import MODEL_ENV, model_dir
    d = model_dir(a.model)
    if d is None:
        sys.exit(f"Modèle introuvable : donner --model ou la variable {MODEL_ENV} (dossier avec QUANT_MANIFEST.json).")
    preuve = Path(a.preuve).read_text(encoding="utf-8") if a.preuve else None
    from karolin.inference.int8 import load
    print(f"Chargement du modèle ({d})…", flush=True)
    t0 = time.time()
    model, tok = load(d)
    print(f"Prêt en {time.time() - t0:.0f} s.", flush=True)
    if a.question:
        show(ask(" ".join(a.question), model, tok, preuve, a.max_new))
        return
    while True:
        try:
            q = input("Question : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        show(ask(q, model, tok, preuve, a.max_new))


if __name__ == "__main__":
    main()
