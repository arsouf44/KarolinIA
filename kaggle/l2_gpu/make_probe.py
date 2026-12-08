"""Construit kaggle/l2_gpu_probe/l2_gpu_probe.py : le MÊME code que l2_gpu.py, précédé de réglages courts.

Sonde réelle du chemin GPU (règle du 2026-12-08 : « garantie de fonctionnement absolue ») : chargement 4 bits sur
T4, mesure AVANT sur 16 questions, quelques pas de CPT et de SFT, points de contrôle, enregistrement ; débit
mesuré pour fixer le budget de la session longue. Kaggle n'envoie que le fichier de code : les réglages sont
donc écrits en tête du fichier, pas passés par l'environnement.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = '''import os  # sonde GPU courte (générée par kaggle/l2_gpu/make_probe.py ; ne pas modifier à la main)
for _k, _v in {"KAROLIN_BUDGET_H": "0.3", "KAROLIN_N_EVAL": "16", "KAROLIN_N_MID": "8", "KAROLIN_N_PPL": "4",
               "KAROLIN_CKPT_MIN": "5", "KAROLIN_N_SEG": "400"}.items():
    os.environ.setdefault(_k, _v)
'''


def build() -> str:
    return HEADER + (HERE / "l2_gpu.py").read_text(encoding="utf-8")


if __name__ == "__main__":
    out = HERE.parent / "l2_gpu_probe" / "l2_gpu_probe.py"
    out.write_text(build(), encoding="utf-8")
    print(out)
