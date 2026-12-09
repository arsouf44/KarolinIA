# %% [markdown]
# # KAROLIN — discuter avec le modèle
#
# 1. À droite, **Session options → Accelerator** : **GPU T4 x2** (rapide) ou **None** (gratuit, 1 à 5 min par réponse).
# 2. Cliquer sur **Run All** (▶▶ en haut). Le chargement prend 2 à 4 minutes.
# 3. Une fenêtre de discussion s'ouvre sous cette cellule : écrire la question, puis **Entrée** ou **Envoyer**.
#
# Chaque réponse est vérifiée dans la base KAROLIN : le modèle ne parle que si la barrière confirme chacune de ses
# affirmations, sinon la mémoire exacte répond avec sa source. Cases à cocher : ses pensées, les probabilités de
# chaque mot, ou sa réponse brute (ces deux-là ne sont pas vérifiées). Aucun accès Internet n'est nécessaire.

# %%
import glob, os, shutil, sys
from pathlib import Path

found = glob.glob("/kaggle/input/**/karolin/inference/chat_ui.py", recursive=True)
CODE = os.environ.get("KAROLIN_CODE") or (str(Path(found[0]).parents[3]) if found else None)
if CODE is None:
    raise SystemExit("Code KAROLIN introuvable : ajouter le jeu « karolin-code » dans Input (à droite).")
DEST = Path(os.environ.get("KAROLIN_REPO", "/tmp/KarolinIA"))
if Path(CODE).resolve() != DEST.resolve():
    shutil.copytree(CODE, DEST, dirs_exist_ok=True)
db = DEST / "knowledge" / "karolin.db"
if not db.exists():
    dbs = glob.glob("/kaggle/input/**/knowledge/karolin.db", recursive=True)
    if not dbs:
        raise SystemExit("Base KAROLIN introuvable : ajouter le jeu « karolin-backup-knowledge-db » dans Input.")
    db.parent.mkdir(parents=True, exist_ok=True)
    print("Copie de la base KAROLIN (2,5 Go)…", flush=True)
    shutil.copyfile(dbs[0], db)
sys.path.insert(0, str(DEST / "src"))
from karolin.inference.chat_ui import lance

validation = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch" or os.environ.get("KAROLIN_SMOKE") == "1"
fenetre = lance(demo=["Légende du sceau de Charles III le Simple, avec les sources"] if validation else None)
