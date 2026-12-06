"""Sondes de mémoire exacte (questions fermées) tirées des notices, sans aucune invention.

Chaque sonde est une question gabaritée sur un champ d'une notice de la mémoire exacte ; la réponse
attendue est la valeur du champ, mot pour mot, avec sa source. Quand le champ est vide, la réponse
attendue est l'abstention explicite (« La notice Karolin ne l'indique pas. ») : le modèle doit
apprendre à ne pas combler un vide (cahier §19). Les sondes servent à deux usages distincts :
  - évaluation de la mémorisation (le modèle a vu la notice : sait-il la restituer exactement ?) ;
  - supervision d'instructions (format question → réponse sourcée, abstention).
Toutes les fiches sont dans le corpus d'entraînement (objectif : tout savoir par cœur). La partition
porte sur les QUESTIONS : pour 10 % des témoins (empreinte), aucune question n'est vue à
l'entraînement → on mesure si le fait lu dans la fiche est restitué sous une forme de question
jamais rencontrée. 5 % des questions d'entraînement sont aussi rejouées en évaluation (`seen`).

Sortie : data/training/text_v0/probes_{train,eval}.jsonl (non versionné) ; comptes sur stdout.
Usage : python -m karolin.training.probes
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ABSTAIN = "La notice Karolin ne l'indique pas."
FIELDS = [  # (champ, question)
    ("date_text", "Quelle est la date du témoin {id} selon la notice Karolin ?"),
    ("place", "Quel est le lieu de délivrance du témoin {id} selon la notice Karolin ?"),
    ("act_type_label", "Quel est le type diplomatique du témoin {id} ?"),
    ("tradition", "Sous quelle forme (tradition) le témoin {id} est-il conservé ?"),
    ("support", "Sur quel support le témoin {id} est-il écrit ?"),
    ("seal_status", "Que dit la notice Karolin du sceau du témoin {id} ?"),
    ("monogram", "Que dit la notice Karolin du monogramme du témoin {id} ?"),
    ("shelfmark", "Quelle est la cote du témoin {id} ?"),
    ("beneficiary", "Qui est le bénéficiaire de l'acte transmis par le témoin {id} ?"),
]


def bucket(key: str, pct: int) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100 < pct


def build(db: Path, out: Path) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    out.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    with (out / "probes_train.jsonl").open("w", encoding="utf-8") as ft, \
         (out / "probes_eval.jsonl").open("w", encoding="utf-8") as fe:
        for w in con.execute("SELECT * FROM witness ORDER BY id"):
            held = bucket(w["id"], 10)
            probes = []
            for field, q in FIELDS:
                v = (str(w[field]).strip() if w[field] is not None else "")
                probes.append((field, q.format(id=w["id"]), v or ABSTAIN, bool(v)))
            s = sov.get(w["sovereign_id"])
            probes.append(("sovereign", f"Au nom de quel souverain le témoin {w['id']} a-t-il été établi ?",
                           s or ABSTAIN, bool(s)))
            for field, q, a, present in probes:
                rec = {"id": f"probe:{w['id']}:{field}", "witness_id": w["id"], "field": field, "question": q,
                       "answer": a, "answerable": present, "source": w["provenance"],
                       "match": "exact" if present else "abstention"}
                (fe if held else ft).write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt[("eval" if held else "train", "réponse" if present else "abstention")] += 1
                if not held and bucket(rec["id"], 5):          # témoin vu : sonde de mémorisation
                    fe.write(json.dumps(rec | {"seen": True}, ensure_ascii=False) + "\n")
                    cnt[("eval_seen", "réponse" if present else "abstention")] += 1
    return {f"{a}/{b}": n for (a, b), n in sorted(cnt.items())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "text_v0"))
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.db), Path(a.out)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
