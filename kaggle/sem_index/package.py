"""Assemble le noyau Kaggle `sem_index.py` : code de `karolin.knowledge.semantic` + `runner.py`.

Usage : python kaggle/sem_index/package.py      (réécrit kaggle/sem_index/sem_index.py)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main() -> None:
    src = (ROOT / "src" / "karolin" / "knowledge" / "semantic.py").read_text()
    src = src.split("# ----------------------------------------------------------------------------- requête locale")[0]
    header = ("# FICHIER ENGENDRÉ par kaggle/sem_index/package.py — ne pas modifier à la main.\n"
              "# Source : src/karolin/knowledge/semantic.py + kaggle/sem_index/runner.py\n")
    root = "\nROOT = Path.cwd()\n"
    body = header + src + root + (HERE / "runner.py").read_text()
    (HERE / "sem_index.py").write_text(body.replace('"__SHARD__"', '"0"'))
    for shard in (0, 1):
        d = HERE.parent / f"sem_index_s{shard}"
        d.mkdir(exist_ok=True)
        (d / "sem_index.py").write_text(body.replace('"__SHARD__"', f'"{shard}"'))
        meta = json.loads((HERE / "kernel-metadata.json").read_text())
        meta["id"] = f"arsenegomez/karolin-semantic-index-s{shard}"
        meta["title"] = f"KAROLIN semantic index s{shard}"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("écrit", d)


if __name__ == "__main__":
    main()
