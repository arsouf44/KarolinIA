"""Protocole d'évaluation visuelle commun à E2a (CPU) et E2b (Kaggle) : mêmes éléments, mêmes plis
groupés, mêmes étiquettes, mêmes mémoires, mêmes métriques.

- Éléments : photographies disponibles (R2) rattachées à un témoin ; domaine S (sceau, revers), D
  (recto), O (verso) ; groupes d'indépendance = témoins reliés par une photographie commune
  (union-find) ; pli = sha1(groupe) mod 5.
- Tâches : T1 sceau → souverain ; T3 type d'acte (recto) ; T4 souverain (recto) ; T2 date (recto,
  médiane des 5 voisins) ; T5 détail (sceau/verso) → recto du même témoin (rang).
- Mémoire d'une requête : éléments entraînables d'autres groupes, du même domaine.

Ce module ne dépend que de numpy (+ sqlite3 pour l'export) : le noyau E2b le télécharge épinglé par
sha256 pour appliquer exactement le même protocole.
Usage : python -m karolin.vision.protocol export [--db knowledge/karolin.db] [--out evaluation/vision_items.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

SEAL = {"sceau", "sceau-revers"}
OTHER = {"verso"}


def fold_of(g, k=5):
    return int(hashlib.sha1(g.encode()).hexdigest(), 16) % k


def load_items(db):
    con = sqlite3.connect(db)
    rows = con.execute("""SELECT i.id, iw.view, i.rights_class, w.id, w.sovereign_id, w.year, w.act_type
                          FROM image_witness iw JOIN image i ON i.id=iw.image_id JOIN witness w ON w.id=iw.witness_id
                          WHERE i.acquisition_status='available_r2'""").fetchall()
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by_img = {}
    for r in rows:
        by_img.setdefault(r[0], []).append(r[3])
    for ws in by_img.values():
        for w in ws[1:]:
            parent[find(w)] = find(ws[0])
    items, seen = [], set()
    for iid, view, rights, wid, sov, year, typ in rows:
        if iid in seen:
            continue
        seen.add(iid)
        dom = "S" if view in SEAL else ("D" if view == "recto" else ("O" if view in OTHER else None))
        if dom is None:
            continue
        items.append({"image_id": iid, "view": view, "domain": dom, "witness": wid, "group": find(wid),
                      "sov": sov, "year": year if (year and 400 <= year <= 1500) else 0, "type": typ,
                      "trainable": rights != "restricted_photographer_copyright"})
    return items


def labels(its: list[dict]) -> dict:
    """Tableaux d'étiquettes et de masques pour une liste d'éléments (ordre conservé)."""
    dom = np.array([it["domain"] for it in its])
    groups_s = np.array([it["group"] for it in its])
    gmap = {g: k for k, g in enumerate(sorted(set(groups_s)))}
    groups = np.array([gmap[g] for g in groups_s], dtype=np.int64)
    folds = np.array([fold_of(g) for g in groups_s])
    trainable = np.array([it["trainable"] for it in its])
    years = np.array([it["year"] for it in its], dtype=np.int64)

    def enc(vals):
        u = sorted({v for v in vals if v is not None})
        mp = {v: k for k, v in enumerate(u)}
        return np.array([mp[v] if v is not None else -1 for v in vals], dtype=np.int64)
    sov_lab = [(f"{it['domain']}|{it['sov']}" if it["sov"] and it["domain"] in "SD" else None) for it in its]
    typ_lab = [(it["type"] if it["domain"] == "D" and it["type"] else None) for it in its]

    def eval_labels(lab, domain, min_groups):
        cnt = {}
        for l, d, g in zip(lab, dom, groups):
            if l is not None and d == domain:
                cnt.setdefault(l, set()).add(g)
        ok = {l for l, s in cnt.items() if len(s) >= min_groups}
        return np.array([l if (l in ok and d == domain) else None for l, d in zip(lab, dom)], dtype=object)
    recto_of = {it["witness"]: k for k, it in enumerate(its) if it["domain"] == "D"}
    inst_pairs = [(k, recto_of[it["witness"]]) for k, it in enumerate(its)
                  if it["domain"] in "SO" and it["witness"] in recto_of]
    return {"dom": dom, "groups": groups, "folds": folds, "trainable": trainable, "years": years,
            "sov": enc(sov_lab), "typ": enc(typ_lab),
            "L_T1": eval_labels(sov_lab, "S", 2), "L_T3": eval_labels(typ_lab, "D", 10),
            "L_T4": eval_labels(sov_lab, "D", 5), "inst_pairs": inst_pairs,
            "gallery_idx": sorted(recto_of.values()),
            "dom_int": np.array([{'S': 0, 'D': 1, 'O': 2}[d] for d in dom], dtype=np.int64)}


def eval_fold(E, P: dict, f: int, knn_cls_eval, knn_year_eval, retrieval_eval) -> dict:
    """Mesures par requête du pli f (fonctions d'évaluation de karolin.vision.adapter)."""
    dom, groups, trainable = P["dom"], P["groups"], P["trainable"]
    qmask = P["folds"] == f
    out = {}
    for key, L, domain in (("T1", P["L_T1"], "S"), ("T3", P["L_T3"], "D"), ("T4", P["L_T4"], "D")):
        dm = dom == domain
        c1, ck, g = knn_cls_eval(E[dm], L[dm], groups[dm], trainable[dm], qmask[dm])
        out[f"{key}_1"], out[f"{key}_k"], out[f"{key}_g"] = c1, ck, g
    dm = dom == "D"
    out["T2_e"], out["T2_g"] = knn_year_eval(E[dm], P["years"][dm], groups[dm], trainable[dm], qmask[dm])
    r = retrieval_eval(E, P["inst_pairs"], P["gallery_idx"], qmask)
    out["T5_r"] = r
    out["T5_g"] = groups[[q for q, t in P["inst_pairs"] if qmask[q]]][:len(r)]
    return out


def summarize(cat: dict, boot) -> dict:
    return {
        "T1_seal_sovereign_top1_1nn": boot(cat["T1_1"], cat["T1_g"]),
        "T1_seal_sovereign_top1_knn": boot(cat["T1_k"], cat["T1_g"]),
        "T3_doc_type_top1_knn": boot(cat["T3_k"], cat["T3_g"]),
        "T4_doc_sovereign_top1_knn": boot(cat["T4_k"], cat["T4_g"]),
        "T2_doc_date_mae_years": boot(cat["T2_e"], cat["T2_g"]),
        "T2_within_25y": boot((cat["T2_e"] <= 25).astype(float), cat["T2_g"]),
        "T5_detail_to_recto_R@1": boot((cat["T5_r"] <= 1).astype(float), cat["T5_g"]),
        "T5_R@10": boot((cat["T5_r"] <= 10).astype(float), cat["T5_g"]),
        "n": {"T1": int(len(cat["T1_1"])), "T3": int(len(cat["T3_k"])), "T4": int(len(cat["T4_k"])),
              "T2": int(len(cat["T2_e"])), "T5": int(len(cat["T5_r"]))},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export"])
    ap.add_argument("--db", default="knowledge/karolin.db")
    ap.add_argument("--out", default="evaluation/vision_items.jsonl")
    a = ap.parse_args(argv)
    items = load_items(a.db)
    with Path(a.out).open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    data = Path(a.out).read_bytes()
    print(json.dumps({"items": len(items), "sha256": hashlib.sha256(data).hexdigest(), "out": a.out}))


if __name__ == "__main__":
    main()
