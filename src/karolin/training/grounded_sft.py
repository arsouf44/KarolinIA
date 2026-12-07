"""Supervision « lecture fidèle » pour le prochain entraînement du modèle de langue (continuation §9, §14, §16).

L1 a appris à restituer des notices de mémoire. Il invente encore (9,3 %) et ne restitue pas les
dates. Dans l'inférence vérifiée (D-022), le modèle ne doit plus se souvenir : il doit lire. On lui
donne une preuve (la notice extraite de la mémoire exacte), il répond **depuis cette preuve
seulement**, ou il s'abstient. Quatre formes d'exemples, toutes tirées des notices, sans invention :

  1. `lecture` : la notice contient le champ demandé → valeur exacte + renvoi à la source ;
  2. `absent` : le champ est absent de la preuve (vide dans la notice, ou retiré de la preuve
     fournie) → abstention explicite ;
  3. `autre_temoin` : la preuve concerne un autre témoin → refus, sans emprunt à cette preuve ;
  4. `premisse` : la question affirme une valeur contredite par la preuve → correction.

Pas de fuite :
- les témoins tenus à l'écart sont ceux des sondes, par la même empreinte que `karolin.training.probes` ;
- leurs exemples vont dans `eval.jsonl` uniquement ;
- les formulations du test B2 (`karolin.evaluation.grounded_eval.PARAPHRASES_TEST`) ne servent jamais
  à l'entraînement, seulement à l'évaluation.

Sortie : data/training/grounded_sft/{train,eval}.jsonl (non versionné) et research/training/grounded_sft_manifest.json.
Usage : python -m karolin.training.grounded_sft
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sqlite3
from pathlib import Path

from karolin.evaluation.grounded_eval import PARAPHRASES, PARAPHRASES_TEST
from karolin.training.probes import ABSTAIN, FIELDS, bucket

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "data" / "training" / "grounded_sft"
LABEL = {"date_text": "Date", "place": "Lieu", "act_type_label": "Type diplomatique", "tradition": "Tradition",
         "support": "Support", "seal_status": "Sceau", "monogram": "Monogramme", "shelfmark": "Cote",
         "beneficiary": "Bénéficiaire", "sovereign": "Souverain"}
TRAIN_Q = {f: [q for ff, q in FIELDS if ff == f] + PARAPHRASES.get(f, []) for f in LABEL}
TRAIN_Q["sovereign"] = ["Au nom de quel souverain le témoin {id} a-t-il été établi ?"] + PARAPHRASES["sovereign"]
OTHER = "La preuve fournie concerne le témoin {other}, pas le témoin {id} : je ne peux pas répondre à partir d'elle."
SYSTEM = ("Réponds uniquement à partir de la preuve. Si la preuve ne contient pas la réponse, dis-le. "
          "N'ajoute aucun fait qui n'y figure pas.")


def notice(w: dict, sov: str | None, keep: set[str]) -> str:
    lines = [f"Notice Karolin du témoin {w['id']} (source : {w['provenance']})"]
    for f in LABEL:
        v = sov if f == "sovereign" else w.get(f)
        if f in keep and v not in (None, ""):
            lines.append(f"{LABEL[f]} : {str(v).strip()}")
    return "\n".join(lines)


def prompt(evidence: str, question: str) -> str:
    return f"{SYSTEM}\n\nPreuve :\n{evidence}\n\nQuestion : {question}\nRéponse :"


def build(seed: int = 1364) -> dict:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    ws = [dict(r) for r in con.execute("SELECT * FROM witness ORDER BY id")]
    rnd = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    files = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "eval")}
    try:
        for i, w in enumerate(ws):
            split = "eval" if bucket(w["id"], 10) else "train"
            qbank = PARAPHRASES_TEST if split == "eval" else TRAIN_Q
            s_name = sov.get(w["sovereign_id"])
            for f in LABEL:
                val = s_name if f == "sovereign" else (str(w[f]).strip() if w.get(f) not in (None, "") else None)
                q = rnd.choice(qbank[f]).format(id=w["id"])
                # 1/2 : lecture, ou absence (champ vide, ou retiré de la preuve une fois sur quatre)
                drop = val is not None and rnd.random() < 0.25
                keep = set(LABEL) - ({f} if drop else set())
                ev = notice(w, s_name, keep)
                if val is not None and not drop:
                    ex = {"kind": "lecture", "answer": f"{val} (notice Karolin {w['id']})"}
                else:
                    ex = {"kind": "absent", "answer": ABSTAIN if not drop else "La preuve fournie ne l'indique pas."}
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:{f}", "split": split, "witness_id": w["id"],
                                               "field": f, "prompt": prompt(ev, q), **ex}, ensure_ascii=False) + "\n")
                cnt[(split, ex["kind"])] += 1
            # 3 : preuve d'un autre témoin (voisin dans l'ordre des identifiants, même partition)
            other = ws[(i + 1) % len(ws)]
            if bucket(other["id"], 10) == (split == "eval"):
                f = rnd.choice(list(LABEL))
                q = rnd.choice(qbank[f]).format(id=w["id"])
                ev = notice(other, sov.get(other["sovereign_id"]), set(LABEL))
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:autre", "split": split, "witness_id": w["id"],
                                               "field": f, "prompt": prompt(ev, q), "kind": "autre_temoin",
                                               "answer": OTHER.format(other=other["id"], id=w["id"])},
                                              ensure_ascii=False) + "\n")
                cnt[(split, "autre_temoin")] += 1
            # 4 : prémisse fausse (support ou souverain), corrigée par la preuve
            if w.get("support") and "papyrus" not in w["support"].lower():
                q = f"Pourquoi le témoin {w['id']} est-il écrit sur papyrus ?"
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:premisse", "split": split, "witness_id": w["id"],
                                               "field": "support", "prompt": prompt(notice(w, s_name, set(LABEL)), q),
                                               "kind": "premisse",
                                               "answer": f"La prémisse est fausse : la notice Karolin {w['id']} indique "
                                                         f"le support « {w['support'].strip()} », pas le papyrus."},
                                              ensure_ascii=False) + "\n")
                cnt[(split, "premisse")] += 1
    finally:
        for f in files.values():
            f.close()
    man = {"dataset": "karolin-grounded-sft-v1", "db_sha256": hashlib.sha256(DB.read_bytes()).hexdigest(),
           "files": {s: hashlib.sha256((OUT / f"{s}.jsonl").read_bytes()).hexdigest() for s in ("train", "eval")},
           "counts": {f"{a}/{b}": n for (a, b), n in sorted(cnt.items())},
           "held_out_rule": "témoins dont l'empreinte tombe dans les 10 % des sondes (karolin.training.probes.bucket)",
           "test_wordings": "formulations B2 réservées à eval ; train : gabarits des sondes + paraphrases de développement",
           "system_instruction": SYSTEM}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (ROOT / "research" / "training" / "grounded_sft_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return man


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=1))
