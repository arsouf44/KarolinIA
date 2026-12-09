# %% [markdown]
# # KAROLIN L2 — parler directement au modèle
#
# Ce notebook charge le modèle entraîné (Qwen3-8B + adaptateur LoRA KAROLIN L2 v3) et permet de lui poser
# soi-même des questions, sans intermédiaire.
#
# **Démarrer :** bouton *Edit* (ou *Copy & Edit*), puis à droite *Session options → Accelerator* :
# - **GPU T4 x2** : rapide (quelques secondes par réponse), consomme le quota GPU hebdomadaire de Kaggle ;
# - **None (CPU)** : gratuit sans quota, mais très lent (plusieurs minutes par réponse).
#
# Puis *Run All*. Le chargement prend 2 à 5 minutes. La dernière cellule ouvre une boîte de saisie.
#
# Ce que l'on voit à chaque réponse :
# - le texte s'écrit **en direct**, jetons spéciaux compris (`<think>`, `</think>`, `<|im_end|>`) ;
# - `pensees=True` : le modèle **réfléchit à voix haute** dans `<think>…</think>` avant de répondre.
#   Attention : L2 a été entraîné **sans** réflexion (bloc `<think>` vide) ; ce mode est hors de son entraînement ;
# - `details=True` : pour chaque jeton produit, sa **probabilité** et les **3 autres jetons** que le modèle envisageait.
#
# Rien ici n'est vérifié : c'est la sortie brute du modèle. La vérification (barrière universelle, mémoire exacte,
# règles) est dans le dépôt KAROLIN (`karolin.inference.exact_memory`, `karolin.inference.reader`, serveur MCP).

# %%
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
BASE = os.environ.get("KAROLIN_BASE", "")          # test local : instantané HF d'un Qwen3
ADAPTER = os.environ.get("KAROLIN_ADAPTER", "")    # test local : dossier du jeu karolin-l2-adapter-v1
NO_ADAPTER = os.environ.get("KAROLIN_NO_ADAPTER") == "1"   # test local de l'interface seule
BATCH_RUN = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Batch" or os.environ.get("KAROLIN_SMOKE") == "1"

# Instructions mot pour mot celles des jeux d'entraînement (`sft_v3.SYSTEM_CB`, `grounded_sft.SYSTEM`)
MEMOIRE = ("Réponds de mémoire, à partir de ce que tu as appris des sources KAROLIN. Si tu ne le sais pas, dis-le. "
           "Cite la source de ta réponse.")
PREUVE = ("Réponds uniquement à partir de la preuve. Si la preuve ne contient pas la réponse, dis-le. "
          "N'ajoute aucun fait qui n'y figure pas.")
# Gabarit de conversation de l'entraînement (Qwen3, mode sans réflexion : bloc <think> vide)
OUVRE = "<|im_start|>user\n"
SANS_REFLEXION = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
AVEC_REFLEXION = "<|im_end|>\n<|im_start|>assistant\n"


def find_adapter() -> Path:
    if ADAPTER:
        return Path(ADAPTER)
    for m in glob.glob("/kaggle/input/**/ADAPTER_MANIFEST.json", recursive=True):
        return Path(m).parent
    raise SystemExit("jeu karolin-l2-adapter-v1 introuvable : l'ajouter dans « Input »")


def find_base() -> str:
    if BASE:
        return BASE
    cands = sorted({str(Path(c).parent) for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
                    if glob.glob(str(Path(c).parent / "*.safetensors")) and "adapter" not in c})
    if not cands:
        raise SystemExit("modèle de base introuvable : ajouter le modèle Qwen3 8B (qwen-lm/qwen-3, transformers 8b) dans « Input »")
    return cands[0]


def torchao_guard() -> None:
    """Images Kaggle avec torchao < 0.16 : la PEFT installée refuse de charger un LoRA ; torchao ne sert pas ici."""
    try:
        import importlib.metadata as md
        from packaging import version
        if version.parse(md.version("torchao")) >= version.parse("0.16.0"):
            return
    except Exception:
        return
    import peft.import_utils as iu
    iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as t
        t.is_torchao_available = lambda: False
    except ImportError:
        pass


# %%
t0 = time.time()
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer  # noqa: E402

base = find_base()
GPU = torch.cuda.is_available()
dtype = torch.float16 if GPU else (torch.float32 if NO_ADAPTER else torch.bfloat16)
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, device_map="auto" if GPU else None)
if not NO_ADAPTER:
    from peft import PeftModel
    ad = find_adapter()
    man = json.loads((ad / "ADAPTER_MANIFEST.json").read_text())
    for f, h in man["files"].items():                       # mêmes fichiers que ceux publiés après l'entraînement
        if hashlib.sha256((ad / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f} : empreinte différente du manifeste, arrêt")
    spec = importlib.util.spec_from_file_location("l2_export", ad / "l2_export.py")
    ex = importlib.util.module_from_spec(spec)
    sys.modules["l2_export"] = ex
    spec.loader.exec_module(ex)
    peft_dir = WORK / "peft_adapter"
    ex.export(ad / man["lora_file"], Path(base) / "config.json", peft_dir, base_name=man.get("base", "Qwen/Qwen3-8B"))
    torchao_guard()
    model = PeftModel.from_pretrained(model, str(peft_dir))
model.eval()
if not GPU:
    torch.set_num_threads(os.cpu_count() or 4)
DEVICE = next(model.parameters()).device
print(f"Modèle prêt en {time.time() - t0:.0f} s — {'GPU' if GPU else 'CPU'}, {dtype}, base {base}"
      f"{'' if NO_ADAPTER else ', adaptateur KAROLIN L2 chargé'}")


# %%
def invite(question: str, preuve: str | None = None, libre: bool = False) -> str:
    q = question.strip()
    if libre:
        return q
    if preuve:
        return f"{PREUVE}\n\nPreuve :\n{preuve.strip()}\n\nQuestion : {q}\nRéponse :"
    return f"{MEMOIRE}\n\nQuestion : {q}\nRéponse :"


def parle(question: str, pensees: bool = False, preuve: str | None = None, libre: bool = False,
          details: bool = False, max_jetons: int | None = None) -> str:
    """Pose une question au modèle et affiche sa réponse en direct.

    pensees : laisse le modèle réfléchir dans <think>…</think> (hors entraînement de L2).
    preuve  : texte montré au modèle comme preuve (consigne « réponds uniquement à partir de la preuve »).
    libre   : la question est envoyée telle quelle, sans la consigne KAROLIN de l'entraînement.
    details : probabilité de chaque jeton produit et les 3 autres jetons envisagés.
    """
    texte = OUVRE + invite(question, preuve, libre) + (AVEC_REFLEXION if pensees else SANS_REFLEXION)
    enc = tok(texte, return_tensors="pt").to(DEVICE)
    n = max_jetons or (2048 if pensees else 400)
    print(f"\n── invite envoyée ({enc['input_ids'].shape[1]} jetons) ──\n{texte}", flush=True)
    print("── réponse du modèle ──", flush=True)
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id,
                             streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=False),
                             output_scores=details, return_dict_in_generate=True)
    gen = out.sequences[0, enc["input_ids"].shape[1]:]
    print(f"\n── {len(gen)} jetons en {time.time() - t:.1f} s ──", flush=True)
    if details:
        print(f"{'jeton':>22}  {'prob.':>6}   autres jetons envisagés")
        for i, scores in enumerate(out.scores):
            p = torch.softmax(scores[0].float(), dim=-1)
            top = torch.topk(p, 4)
            chosen = int(gen[i])
            others = [(tok.decode([int(j)]), float(v)) for v, j in zip(top.values, top.indices) if int(j) != chosen][:3]
            print(f"{tok.decode([chosen])!r:>22}  {float(p[chosen]):6.1%}   "
                  + "  ".join(f"{s!r} {v:.1%}" for s, v in others))
    return tok.decode(gen, skip_special_tokens=False)


# %% [markdown]
# ## Exemples (modifier la question, puis Maj+Entrée)
# Les tournures de l'entraînement donnent les meilleures réponses :
# - « De mémoire, quels types de sceaux de Raoul inventorie Douët d'Arcq ? »
# - « De mémoire, cite les lectures publiées de la légende sigillaire de Carloman II, avec leurs sources. »
# - « De mémoire, quelles études évoquent le monogramme de Philippe Ier ? Donne les pages. »
# - « De mémoire, dans quel état est le sceau de l'acte AD14-H-1502-1269 ? »

# %%
parle("De mémoire, cite les lectures publiées de la légende sigillaire de Charles III, avec leurs sources.",
      max_jetons=24 if BATCH_RUN else None)

# %% [markdown]
# ## Conversation libre
# Taper une question puis Entrée. Préfixes : `!p ` = avec pensées, `!d ` = avec détails des probabilités,
# `!l ` = question libre sans consigne KAROLIN (combinables : `!p!d `). Ligne vide pour arrêter.

# %%
if not BATCH_RUN:
    while True:
        q = input("Question : ").strip()
        if not q:
            break
        opts = {"pensees": False, "details": False, "libre": False}
        while q[:2] in ("!p", "!d", "!l"):
            opts[{"!p": "pensees", "!d": "details", "!l": "libre"}[q[:2]]] = True
            q = q[2:].lstrip()
        parle(q, **opts)
