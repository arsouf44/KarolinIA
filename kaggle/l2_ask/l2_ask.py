"""KAROLIN L2 — une question du commanditaire posée au modèle entraîné (GPU T4 x2), sous barrière et en brut.

Sorties : réponse KAROLIN vérifiée (`karolin.inference.free`), sortie brute du modèle sans réflexion, puis avec
réflexion (pensées visibles) ; les deux sorties brutes sont NON VÉRIFIÉES. Tout est écrit dans /kaggle/working/reponse.json.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

Q = os.environ.get("KAROLIN_Q") or (
    "Pourquoi le sceau de Raoul de Bourgogne (923-936) se distingue-t-il des sceaux royaux carolingiens traditionnels, "
    "et que nous apprend cette singularité iconographique sur la conception, la représentation et la légitimation "
    "de son pouvoir royal ?")
T0 = time.time()
REPO = Path("/tmp/KarolinIA")
if not (REPO / "src" / "karolin").exists():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "claude/determined-dirac-l2gm82",
                    "https://github.com/arsouf44/KarolinIA.git", str(REPO)], check=True)
db = REPO / "knowledge" / "karolin.db"
if not db.exists():
    shutil.copyfile(glob.glob("/kaggle/input/**/knowledge/karolin.db", recursive=True)[0], db)
sys.path.insert(0, str(REPO / "src"))
import torch  # noqa: E402
from karolin.inference.chat_ui import AVEC_REFLEXION, OUVRE, SANS_REFLEXION, charger  # noqa: E402
from karolin.inference.free import answer, show  # noqa: E402
from karolin.training.sft_v3 import SYSTEM_CB  # noqa: E402

print("GPU :", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
m = charger()
res = {"question": Q, "machine": m.info}
t = time.time()
v = answer(Q, lambda p: m.une_ligne(p))
res["verifiee"] = v
print("\n=========== RÉPONSE KAROLIN VÉRIFIÉE ===========\n" + show(v), f"\n({time.time() - t:.0f} s)", flush=True)
invite = OUVRE + f"{SYSTEM_CB}\n\nQuestion : {Q}\nRéponse :"
print("\n=========== MODÈLE BRUT, SANS RÉFLEXION (NON VÉRIFIÉ) ===========", flush=True)
t = time.time()
res["brut"] = m.flux(invite + SANS_REFLEXION, 700)
res["brut_s"] = round(time.time() - t, 1)
print("\n=========== MODÈLE BRUT, AVEC PENSÉES (NON VÉRIFIÉ) ===========", flush=True)
t = time.time()
res["pensees"] = m.flux(invite + AVEC_REFLEXION, 3000)
res["pensees_s"] = round(time.time() - t, 1)
res["total_s"] = round(time.time() - T0, 1)
Path("/kaggle/working/reponse.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(f"\nterminé en {res['total_s']} s", flush=True)
