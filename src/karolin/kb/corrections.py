"""Corrections argumentées des attributions du catalogue, appliquées à la mémoire exacte.

L'instantané du site Karolin n'est jamais modifié (lecture seule). Une correction vit dans
`data/corrections/*.json` avec la valeur d'origine, la preuve paginée, les objections et ce qui
reste à vérifier ; elle est appliquée à la base (colonne corrigée + provenance « correction:C-xxx »)
et la valeur d'origine reste lisible dans `raw_json`.

Usage : python -m karolin.kb.corrections     (aussi appelé à la fin de karolin.kb.build)
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
SRC = ROOT / "data" / "corrections" / "seal_types.json"


def load(path: Path = SRC) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["corrections"] if path.exists() else []


def apply(con: sqlite3.Connection, corrections: list[dict] | None = None) -> list[str]:
    done = []
    for c in corrections if corrections is not None else load():
        kind, _, key = c["target"].partition(":")
        if kind != "seal_type" or c["field"] != "sovereign_id":
            raise ValueError(f"{c['id']} : cible non prise en charge {c['target']}/{c['field']}")
        row = con.execute("SELECT sovereign_id, provenance FROM seal_type WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError(f"{c['id']} : {key} absent de la mémoire")
        if row[0] != c["original"] and row[0] != c["value"]:
            raise ValueError(f"{c['id']} : valeur d'origine {row[0]!r} ≠ {c['original']!r} (catalogue changé ?)")
        if not con.execute("SELECT 1 FROM sovereign WHERE id=?", (c["value"],)).fetchone():
            raise KeyError(f"{c['id']} : souverain {c['value']} inconnu")
        prov = row[1] or ""
        tag = f"correction:{c['id']} ({c['status']})"
        if tag not in prov:
            prov = f"{prov} | {tag}" if prov else tag
        con.execute("UPDATE seal_type SET sovereign_id=?, provenance=? WHERE id=?", (c["value"], prov, key))
        done.append(f"{c['id']} {key}.{c['field']} : {row[0]!r} → {c['value']!r}")
    con.commit()
    return done


def main(argv=None) -> int:
    con = sqlite3.connect(DB)
    for line in apply(con):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
