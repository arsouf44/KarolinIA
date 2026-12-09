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
# **Par défaut, chaque question passe par le système KAROLIN complet** (`karolin.inference.free`) : la question est
# comprise (souverain, témoin, n° Douët d'Arcq, ce qui est demandé), reposée au modèle sous la forme de son
# entraînement ; sa réponse ne sort que si la barrière universelle recalcule dans la base chacune de ses affirmations
# porteuses ; sinon c'est la mémoire exacte KAROLIN qui répond, avec sa source. La sortie brute du modèle et le
# verdict de la barrière sont affichés à côté. Les modes `pensees`, `details` et `brut` montrent la sortie brute
# du modèle seule : elle n'est PAS vérifiée et peut contenir des références inventées.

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
# Code et base KAROLIN : dépôt public (accès Internet de la session) et jeu karolin-backup-knowledge-db
REPO = Path(os.environ.get("KAROLIN_REPO", "/tmp/KarolinIA"))
BRANCH = "claude/determined-dirac-l2gm82"
if not (REPO / "src" / "karolin").exists():
    import subprocess
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, "https://github.com/arsouf44/KarolinIA.git", str(REPO)],
                   check=True)
db = REPO / "knowledge" / "karolin.db"
if not db.exists():
    import shutil
    src = (glob.glob("/kaggle/input/**/knowledge/karolin.db", recursive=True) or [None])[0]
    if src is None:
        raise SystemExit("base KAROLIN introuvable : ajouter le jeu karolin-backup-knowledge-db dans « Input »")
    shutil.copyfile(src, db)
sys.path.insert(0, str(REPO / "src"))
from karolin.inference.free import answer as karolin_answer, show as karolin_show  # noqa: E402
print("Code et base KAROLIN prêts :", db, f"{db.stat().st_size / 1e9:.2f} Go")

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


def brut(question: str, pensees: bool = False, preuve: str | None = None, libre: bool = False,
          details: bool = False, max_jetons: int | None = None) -> str:
    """Sortie BRUTE du modèle, NON VÉRIFIÉE, affichée en direct.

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


def modele_une_ligne(prompt: str, max_jetons: int = 300) -> str:
    """Comme à l'évaluation : gabarit d'entraînement, décodage glouton, première ligne."""
    enc = tok(OUVRE + prompt + SANS_REFLEXION, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        g = model.generate(**enc, max_new_tokens=max_jetons, do_sample=False, pad_token_id=tok.eos_token_id,
                           stop_strings=["\n", "<|im_end|>"], tokenizer=tok)
    return tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip()


def parle(question: str, max_jetons: int = 300) -> dict:
    """Réponse KAROLIN vérifiée (modèle sous barrière, sinon mémoire exacte), avec la sortie brute et le verdict."""
    t = time.time()
    res = karolin_answer(question, lambda p: modele_une_ligne(p, max_jetons))
    print(karolin_show(res))
    print(f"({time.time() - t:.1f} s)")
    return res


# %% [markdown]
# ## Exemples (modifier la question, puis Maj+Entrée)
# `parle(…)` : réponse vérifiée ; `brut(…, pensees=True, details=True)` : sortie brute non vérifiée.
# Nommer le souverain (avec son épithète si le nom est partagé : Charles III le Simple / le Gros), la cote d'un témoin
# Karolin ou le n° Douët d'Arcq, et ce qui est demandé :
# - « Le sceau de Raoul » (dossier sigillaire complet)
# - « De mémoire, quels types de sceaux de Raoul inventorie Douët d'Arcq ? »
# - « De mémoire, cite les lectures publiées de la légende sigillaire de Carloman II, avec leurs sources. »
# - « De mémoire, quelles études évoquent le monogramme de Philippe Ier ? Donne les pages. »
# - « De mémoire, dans quel état est le sceau de l'acte AD14-H-1502-1269 ? »

# %%
parle("De mémoire, cite les lectures publiées de la légende sigillaire de Charles III le Simple, avec leurs sources.",
      max_jetons=24 if BATCH_RUN else 300)
if BATCH_RUN:                                   # passage de validation : les modes bruts aussi
    brut("Combien de types de sceaux de Raoul Douët d'Arcq inventorie-t-il ?", pensees=True, details=True, max_jetons=6)

# %% [markdown]
# ## Conversation libre
# Taper une question puis Entrée : réponse KAROLIN vérifiée, sortie brute du modèle et verdict de la barrière.
# Préfixes (sortie brute seule, NON VÉRIFIÉE) : `!b ` = brute en direct, `!p ` = avec pensées,
# `!d ` = avec détails des probabilités, `!l ` = sans consigne KAROLIN (combinables : `!p!d `). Ligne vide pour arrêter.

# %%
if not BATCH_RUN:
    while True:
        q = input("Question : ").strip()
        if not q:
            break
        opts, raw_mode = {"pensees": False, "details": False, "libre": False}, False
        while q[:2] in ("!p", "!d", "!l", "!b"):
            raw_mode = True
            if q[:2] != "!b":
                opts[{"!p": "pensees", "!d": "details", "!l": "libre"}[q[:2]]] = True
            q = q[2:].lstrip()
        if raw_mode:
            brut(q, **opts)
        else:
            parle(q)
