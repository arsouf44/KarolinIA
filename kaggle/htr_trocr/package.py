"""Assemble le noyau Kaggle `htr_trocr.py` : code de `karolin.htr.catmus_eval` (sans son point
d'entrée) + liste figée des fichiers CATMuS (data/htr/catmus/SOURCE.json) + `runner.py`.

Usage : python kaggle/htr_trocr/package.py      (réécrit kaggle/htr_trocr/htr_trocr.py)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main() -> None:
    src = (ROOT / "src" / "karolin" / "htr" / "catmus_eval.py").read_text()
    src = src.split('\nif __name__ == "__main__":')[0]
    src = src.replace("ROOT = Path(__file__).resolve().parents[3]", "ROOT = Path.cwd()")
    source = json.loads((ROOT / "data" / "htr" / "catmus" / "SOURCE.json").read_text())
    pinned = (f"\n\nCATMUS_REVISION = {source['revision']!r}\n"
              f"CATMUS_FILES = {json.dumps(source['files'], indent=1)}\n\n")
    header = ("# FICHIER ENGENDRÉ par kaggle/htr_trocr/package.py — ne pas modifier à la main.\n"
              "# Source : src/karolin/htr/catmus_eval.py + kaggle/htr_trocr/runner.py\n")
    (HERE / "htr_trocr.py").write_text(header + src + pinned + (HERE / "runner.py").read_text())
    print("écrit", HERE / "htr_trocr.py")


if __name__ == "__main__":
    main()
