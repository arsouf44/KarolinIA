"""E2a — Entraînement et évaluation du KAROLIN-Adapter v0 sur représentations gelées (E1).

Protocole : validation croisée groupée à 5 plis (groupes d'indépendance = témoins reliés par
photographie commune). Pour chaque pli f : adaptateur entraîné sur les éléments entraînables des
autres plis ; requêtes = éléments du pli f ; mémoire = éléments entraînables d'autres groupes.
Baseline : même code, adaptateur = identité (représentation gelée normalisée).

Usage : PYTHONPATH=src python experiments/e2_adapter/run_e2a.py --emb-dir <E1 out> --keys dinov3L:cls,dinov3L:avg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from karolin.vision.adapter import (TrainCfg, train_adapter, embed, l2n_np, knn_cls_eval,  # noqa: E402
                                    knn_year_eval, retrieval_eval, boot)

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
            parent[x] = parent[parent[x]]; x = parent[x]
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


def load_Z(emb_dir: Path, keys: list[str], ids: list[str]):
    parts = []
    for key in keys:
        model, kind = key.split(":")
        mids = json.loads((emb_dir / f"emb_{model}_global_ids.json").read_text())
        X = np.load(emb_dir / f"emb_{model}_global_{kind}.npy").astype(np.float32)
        pos = {m: i for i, m in enumerate(mids)}
        parts.append((pos, l2n_np(X)))
    keep = [i for i in ids if all(i in p for p, _ in parts)]
    Z = np.concatenate([X[[p[i] for i in keep]] for p, X in parts], axis=1)
    return keep, Z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--keys", default="dinov3L:cls,dinov3L:avg")
    ap.add_argument("--db", default="knowledge/karolin.db")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--save-model", default=None, help="chemin .pt pour l'adaptateur entraîné sur TOUT l'entraînable")
    a = ap.parse_args(argv)
    t0 = time.time()
    items = load_items(a.db)
    keys = a.keys.split(",")
    ids, Z = load_Z(Path(a.emb_dir), keys, [it["image_id"] for it in items])
    byid = {it["image_id"]: it for it in items}
    its = [byid[i] for i in ids]
    N = len(its)
    dom = np.array([it["domain"] for it in its])
    groups_s = np.array([it["group"] for it in its])
    gmap = {g: k for k, g in enumerate(sorted(set(groups_s)))}
    groups = np.array([gmap[g] for g in groups_s], dtype=np.int64)
    folds = np.array([fold_of(g) for g in groups_s])
    trainable = np.array([it["trainable"] for it in its])
    years = np.array([it["year"] for it in its], dtype=np.int64)
    # étiquettes catégorielles propres à chaque domaine (sceau ≠ document)
    def enc(vals):
        u = sorted({v for v in vals if v is not None})
        mp = {v: k for k, v in enumerate(u)}
        return np.array([mp[v] if v is not None else -1 for v in vals], dtype=np.int64), u
    sov_lab = [(f"{it['domain']}|{it['sov']}" if it["sov"] and it["domain"] in "SD" else None) for it in its]
    typ_lab = [(it["type"] if it["domain"] == "D" and it["type"] else None) for it in its]
    sov, _ = enc(sov_lab)
    typ, _ = enc(typ_lab)
    # classes évaluées : celles présentes dans ≥ 2 groupes (comme evaluation/splits)
    def eval_labels(lab, domain, min_groups):
        cnt = {}
        for l, d, g in zip(lab, dom, groups):
            if l is not None and d == domain:
                cnt.setdefault(l, set()).add(g)
        ok = {l for l, s in cnt.items() if len(s) >= min_groups}
        return np.array([l if (l in ok and d == domain) else None for l, d in zip(lab, dom)], dtype=object)
    L_T1 = eval_labels(sov_lab, "S", 2)
    L_T3 = eval_labels(typ_lab, "D", 10)
    L_T4 = eval_labels(sov_lab, "D", 5)
    recto_of = {it["witness"]: k for k, it in enumerate(its) if it["domain"] == "D"}
    inst_pairs = [(k, recto_of[it["witness"]]) for k, it in enumerate(its)
                  if it["domain"] in "SO" and it["witness"] in recto_of]
    gallery_idx = sorted(recto_of.values())
    dom_int = np.array([{'S': 0, 'D': 1, 'O': 2}[d] for d in dom], dtype=np.int64)
    cfg = TrainCfg(epochs=a.epochs)
    print(json.dumps({"N": N, "dim": Z.shape[1], "keys": keys, "inst_pairs": len(inst_pairs),
                      "n_T1": int((L_T1 != None).sum()), "n_T4": int((L_T4 != None).sum())}), flush=True)  # noqa: E711

    results = {}
    for variant in ("frozen", "adapter"):
        acc = {k: [] for k in ("T1_1", "T1_k", "T1_g", "T3_1", "T3_k", "T3_g", "T4_1", "T4_k", "T4_g", "T2_e", "T2_g", "T5_r", "T5_g")}
        hists = []
        for f in range(5):
            qmask = folds == f
            trmask = trainable & (folds != f)
            if variant == "frozen":
                E = l2n_np(Z)
            else:
                m, hist = train_adapter(Z, sov, typ, years, groups, inst_pairs, trmask, cfg,
                                        log=lambda h, f=f: print(f"  fold {f}", h, flush=True), domains=dom_int)
                hists.append(hist[-1]); E = embed(m, Z)
            # sceaux : mémoire = sceaux uniquement ; documents : rectos uniquement
            for key, L, domain in (("T1", L_T1, "S"), ("T3", L_T3, "D"), ("T4", L_T4, "D")):
                dm = dom == domain
                Ed = E[dm]
                c1, ck, g = knn_cls_eval(Ed, L[dm], groups[dm], trainable[dm], qmask[dm])
                acc[f"{key}_1"].append(c1); acc[f"{key}_k"].append(ck); acc[f"{key}_g"].append(g)
            dm = dom == "D"
            e, g = knn_year_eval(E[dm], years[dm], groups[dm], trainable[dm], qmask[dm])
            acc["T2_e"].append(e); acc["T2_g"].append(g)
            r = retrieval_eval(E, inst_pairs, gallery_idx, qmask)
            acc["T5_r"].append(r); acc["T5_g"].append(groups[[q for q, t in inst_pairs if qmask[q]]][:len(r)])
        cat = {k: np.concatenate(v) if v else np.array([]) for k, v in acc.items()}
        results[variant] = {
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
            **({"final_train_losses_per_fold": hists} if hists else {}),
        }
        print(variant, json.dumps({k: v for k, v in results[variant].items() if k != "final_train_losses_per_fold"}), flush=True)
    results["config"] = {"keys": keys, "train_cfg": cfg.__dict__, "N": N, "dim": int(Z.shape[1]),
                         "sec": round(time.time() - t0, 1)}
    if a.save_model:
        import torch
        m, hist = train_adapter(Z, sov, typ, years, groups, inst_pairs, trainable, cfg, domains=dom_int)
        torch.save({"state_dict": m.state_dict(), "d_in": Z.shape[1], "cfg": cfg.__dict__, "keys": keys,
                    "trained_on": int(trainable.sum())}, a.save_model)
        results["final_model"] = {"path": a.save_model, "final_losses": hist[-1]}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
