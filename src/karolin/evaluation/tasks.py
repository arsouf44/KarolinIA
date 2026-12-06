"""Définition des tâches d'évaluation visuelle et de leurs partitions (sans fuite).

Principes (cahier §21-22) :
- l'unité d'indépendance est le TÉMOIN (pièce) : toutes les images d'un même témoin sont dans
  la même partition ; une image n'est jamais comparée à une autre image du même témoin ;
- protocoles séparés pour les sceaux : « empreinte inédite d'un souverain connu » (le témoin
  est exclu de la mémoire mais d'autres témoins du souverain y restent) et « souverain inconnu »
  (tous les témoins du souverain sont exclus : le système doit s'abstenir) ;
- les images à droits restreints (photographies Kornbluth) n'entrent jamais dans les
  ensembles d'entraînement ni dans la mémoire de référence ; elles peuvent servir de requêtes.

Les étiquettes proviennent des notices Karolin (information éditoriale, cf. epistemic) :
elles servent de supervision et de référence, pas de vérité absolue.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

SEAL_VIEWS = ("sceau", "sceau-revers")
DOC_VIEWS = ("recto",)


@dataclass
class Task:
    name: str
    kind: str                 # classification | regression | retrieval
    description: str
    items: list = field(default_factory=list)   # dicts: image_id, witness_id, label, trainable
    meta: dict = field(default_factory=dict)


def _rows(con, sql, args=()):
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(sql, args)]


def fold_of(witness_id: str, k: int = 5) -> int:
    """Pli déterministe (hachage du témoin) : reproductible et indépendant de l'ordre."""
    return int(hashlib.sha1(witness_id.encode()).hexdigest(), 16) % k


def build_tasks(db_path: str | Path, min_witness_per_class: int = 2) -> dict[str, Task]:
    con = sqlite3.connect(db_path)
    base = """SELECT i.id image_id, iw.view, i.rights_class, w.id witness_id, w.sovereign_id,
                     w.queen_id, w.year, w.act_type, w.tradition_class
              FROM image_witness iw JOIN image i ON i.id = iw.image_id JOIN witness w ON w.id = iw.witness_id
              WHERE i.acquisition_status = 'available_r2'"""
    allrows = _rows(con, base)
    # Groupes d'indépendance : témoins reliés par une photographie commune (union-find).
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_img = {}
    for r in allrows:
        by_img.setdefault(r["image_id"], []).append(r["witness_id"])
    for ws in by_img.values():
        for w in ws[1:]:
            parent[find(w)] = find(ws[0])
    for r in allrows:
        r["trainable"] = r["rights_class"] != "restricted_photographer_copyright"
        r["group"] = find(r["witness_id"])
    # Une photographie partagée n'est utilisée qu'une fois par tâche (première occurrence).
    tasks: dict[str, Task] = {}

    # T1 — sceau → souverain (auteur de l'acte scellé)
    seals = [r for r in allrows if r["view"] in SEAL_VIEWS and r["sovereign_id"]]
    wit_per = {}
    for r in seals:
        wit_per.setdefault(r["sovereign_id"], set()).add(r["witness_id"])
    known = {k for k, v in wit_per.items() if len(v) >= min_witness_per_class}
    t1 = Task("T1_seal_sovereign", "classification",
              "Identifier le souverain à partir d'une photographie de sceau (témoin exclu de la mémoire).")
    t1o = Task("T1o_seal_open_set", "open_set",
               "Reconnaître qu'un sceau n'appartient à aucun souverain de la mémoire (souverain entièrement exclu).")
    for r in seals:
        it = {"image_id": r["image_id"], "witness_id": r["witness_id"], "group": r["group"], "label": r["sovereign_id"],
              "trainable": r["trainable"], "fold": fold_of(r["group"]),
              "tradition": r["tradition_class"], "year": r["year"]}
        (t1.items if r["sovereign_id"] in known else t1o.items).append(it)
    t1.meta = {"classes": sorted(known), "n_classes": len(known)}
    t1o.meta = {"unknown_classes": sorted(set(wit_per) - known)}
    tasks[t1.name] = t1
    tasks[t1o.name] = t1o

    # T2 — datation d'un acte (recto) ; T3 — type diplomatique ; T4 — souverain émetteur
    docs = [r for r in allrows if r["view"] in DOC_VIEWS]
    t2 = Task("T2_doc_date", "regression", "Dater un acte à partir de la photographie du recto (années).")
    for r in docs:
        if r["year"] and 400 <= r["year"] <= 1500:
            t2.items.append({"image_id": r["image_id"], "witness_id": r["witness_id"], "group": r["group"],
                             "label": r["year"], "trainable": r["trainable"], "fold": fold_of(r["group"])})
    tasks[t2.name] = t2

    def cls_task(name, desc, key, min_w):
        cnt = {}
        for r in docs:
            if r[key]:
                cnt.setdefault(r[key], set()).add(r["witness_id"])
        keep = {k for k, v in cnt.items() if len(v) >= min_w}
        t = Task(name, "classification", desc)
        for r in docs:
            if r[key] in keep:
                t.items.append({"image_id": r["image_id"], "witness_id": r["witness_id"], "group": r["group"],
                                "label": r[key], "trainable": r["trainable"], "fold": fold_of(r["group"])})
        t.meta = {"classes": sorted(keep), "n_classes": len(keep), "min_witness_per_class": min_w}
        return t

    tasks["T3_doc_type"] = cls_task("T3_doc_type", "Type diplomatique de l'acte (recto).", "act_type", 10)
    tasks["T4_doc_sovereign"] = cls_task("T4_doc_sovereign", "Souverain émetteur à partir du recto.", "sovereign_id", 5)

    # T5 — recherche d'instance : d'une vue de détail (sceau, verso) retrouver le recto du même témoin
    rect = {r["witness_id"]: r["image_id"] for r in docs}
    t5 = Task("T5_detail_to_recto", "retrieval",
              "Retrouver le recto d'un témoin à partir d'une autre vue (sceau, verso) parmi tous les rectos.")
    for r in allrows:
        if r["view"] in ("sceau", "sceau-revers", "verso") and r["witness_id"] in rect:
            t5.items.append({"image_id": r["image_id"], "witness_id": r["witness_id"], "group": r["group"],
                             "label": rect[r["witness_id"]], "view": r["view"]})
    t5.meta = {"gallery": sorted(rect.values())}
    tasks[t5.name] = t5
    return tasks


def save(tasks: dict[str, Task], outdir: str | Path) -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t in tasks.values():
        seen, uniq = set(), []
        for it in t.items:
            if it["image_id"] not in seen:
                seen.add(it["image_id"]); uniq.append(it)
        t.items = uniq
        with (out / f"{t.name}.jsonl").open("w") as f:
            for it in t.items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        (out / f"{t.name}.meta.json").write_text(json.dumps(
            {"name": t.name, "kind": t.kind, "description": t.description, **t.meta}, ensure_ascii=False, indent=1))
        summary[t.name] = {"n_items": len(t.items), "n_witnesses": len({i["witness_id"] for i in t.items}),
                           **({"n_classes": t.meta["n_classes"]} if "n_classes" in t.meta else {})}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    import sys
    db = sys.argv[1] if len(sys.argv) > 1 else "knowledge/karolin.db"
    print(json.dumps(save(build_tasks(db), "evaluation/splits"), indent=1))
