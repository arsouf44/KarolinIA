"""Assemble le noyau Kaggle `sem_index.py` : code de `karolin.knowledge.semantic` + `runner.py`.

Usage : python kaggle/sem_index/package.py      (réécrit kaggle/sem_index/sem_index.py)
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main() -> None:
    src = (ROOT / "src" / "karolin" / "knowledge" / "semantic.py").read_text()
    src = src.split("# ----------------------------------------------------------------------------- requête locale")[0]
    header = ("# FICHIER ENGENDRÉ par kaggle/sem_index/package.py — ne pas modifier à la main.\n"
              "# Source : src/karolin/knowledge/semantic.py + kaggle/sem_index/runner.py\n")
    root = "\nROOT = Path.cwd()\n"
    (HERE / "sem_index.py").write_text(header + src + root + (HERE / "runner.py").read_text())
    print("écrit", HERE / "sem_index.py")


if __name__ == "__main__":
    main()
