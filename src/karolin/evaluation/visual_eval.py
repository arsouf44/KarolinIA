"""Évaluation des représentations visuelles sur les tâches T1–T5 (evaluation/splits).

Méthodes évaluées pour chaque jeu de plongements :
- kNN cosinus « leave-one-witness-out » (LOWO) : la mémoire de référence contient toutes les
  images entraînables SAUF celles du témoin interrogé (aucune fuite intra-témoin) ;
- sonde linéaire (régression logistique / ridge) en validation croisée groupée par témoin (5 plis) ;
- monde ouvert : AUROC du score de similarité maximale (souverains connus vs exclus) ;
- recherche d'instance : rang du recto correct parmi tous les rectos.
Intervalles de confiance : bootstrap sur les témoins (1 000 tirages).

Usage : python -m karolin.evaluation.visual_eval --emb-dir <dossier de sorties E1> [--out …]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)


def l2n(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_task(split_dir: Path, name: str):
    items = [json.loads(l) for l in (split_dir / f"{name}.jsonl").open()]
    meta = json.loads((split_dir / f"{name}.meta.json").read_text())
    return items, meta


def load_embeddings(emb_dir: Path):
    """Découvre les jeux de plongements globaux : emb_<clé>_global_{cls,avg}.npy (+ _ids.json)."""
    sets = {}
    for ids_f in sorted(emb_dir.glob("emb_*_global_ids.json")):
        key = ids_f.name[len("emb_"):-len("_global_ids.json")]
        ids = json.loads(ids_f.read_text())
        for kind in ("cls", "avg"):
            f = emb_dir / f"emb_{key}_global_{kind}.npy"
            if f.exists():
                sets[f"{key}:{kind}"] = (ids, np.load(f))
        if key == "hog":
            sets["hog"] = (ids, np.load(emb_dir / "emb_hog_global.npy"))
    for f in sorted(emb_dir.glob("emb_*_concat.npy")):
        pass
    return sets


def bootstrap_ci(per_item_values, groups, n=1000, stat=np.mean):
    vals = np.asarray(per_item_values, dtype=float)
    groups = np.asarray(groups)
    if len(vals) == 0:
        return None
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    stats = []
    for _ in range(n):
        gs = RNG.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx_by_g[g] for g in gs])
        stats.append(stat(vals[ii]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return round(float(stat(vals)), 4), round(float(lo), 4), round(float(hi), 4)


def macro_f1(y_true, y_pred):
    labels = sorted(set(y_true))
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def auroc(pos_scores, neg_scores):
    """AUROC (probabilité qu'un connu ait un score supérieur à un inconnu)."""
    pos, neg = np.asarray(pos_scores), np.asarray(neg_scores)
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


class EmbIndex:
    def __init__(self, ids, X):
        self.pos = {i: k for k, i in enumerate(ids)}
        self.X = l2n(X)

    def get(self, image_ids):
        keep = [i for i in image_ids if i in self.pos]
        return keep, self.X[[self.pos[i] for i in keep]]


def knn_classify(items, E: EmbIndex, k=5):
    ids, X = E.get([it["image_id"] for it in items])
    byid = {it["image_id"]: it for it in items}
    its = [byid[i] for i in ids]
    wit = np.array([it.get("group", it["witness_id"]) for it in its])
    lab = np.array([it["label"] for it in its])
    train = np.array([it.get("trainable", True) for it in its])
    S = X @ X.T
    preds1, predsk, top5, maxsim = [], [], [], []
    for q in range(len(its)):
        mask = train & (wit != wit[q])
        s = np.where(mask, S[q], -np.inf)
        order = np.argsort(-s)
        valid = order[np.isfinite(s[order])]
        if len(valid) == 0:
            preds1.append(None); predsk.append(None); top5.append(False); maxsim.append(-1); continue
        preds1.append(lab[valid[0]])
        votes = defaultdict(float)
        for j in valid[:k]:
            votes[lab[j]] += float(s[j])
        ranked = sorted(votes, key=lambda c: -votes[c])
        predsk.append(ranked[0])
        # top-5 classes par meilleure similarité de classe
        seen = []
        for j in valid:
            if lab[j] not in seen:
                seen.append(lab[j])
            if len(seen) == 5:
                break
        top5.append(lab[q] in seen)
        maxsim.append(float(s[valid[0]]))
    y = list(lab)
    c1 = [int(p == t) for p, t in zip(preds1, y)]
    ck = [int(p == t) for p, t in zip(predsk, y)]
    return {
        "n": len(y),
        "top1_1nn": bootstrap_ci(c1, wit),
        "top1_knn": bootstrap_ci(ck, wit),
        "top5": bootstrap_ci([int(x) for x in top5], wit),
        "macro_f1_knn": round(macro_f1(y, predsk), 4),
    }, (ids, np.array(maxsim), np.array(c1))


def open_set(known_items, unknown_items, E: EmbIndex):
    """Score = similarité max à la mémoire (images entraînables des souverains connus, témoin exclu)."""
    kids, KX = E.get([it["image_id"] for it in known_items])
    byid = {it["image_id"]: it for it in known_items}
    kits = [byid[i] for i in kids]
    kwit = np.array([it.get("group", it["witness_id"]) for it in kits])
    ktrain = np.array([it.get("trainable", True) for it in kits])
    uids, UX = E.get([it["image_id"] for it in unknown_items])
    S = KX @ KX.T
    pos = []
    for q in range(len(kits)):
        s = np.where(ktrain & (kwit != kwit[q]), S[q], -np.inf)
        pos.append(float(s.max()))
    neg = list((UX @ KX[ktrain].T).max(1)) if len(uids) else []
    a = auroc(pos, neg)
    # taux de faux « connus » quand on garde 95 % des vrais connus
    thr = float(np.percentile(pos, 5)) if pos else None
    fpr95 = float(np.mean(np.array(neg) >= thr)) if neg else None
    return {"n_known": len(pos), "n_unknown": len(neg), "auroc": None if a is None else round(a, 4),
            "fpr_at_95tpr": None if fpr95 is None else round(fpr95, 4)}


def knn_regress(items, E: EmbIndex, k=5):
    ids, X = E.get([it["image_id"] for it in items])
    byid = {it["image_id"]: it for it in items}
    its = [byid[i] for i in ids]
    wit = np.array([it.get("group", it["witness_id"]) for it in its])
    y = np.array([it["label"] for it in its], dtype=float)
    train = np.array([it.get("trainable", True) for it in its])
    S = X @ X.T
    err = []
    for q in range(len(its)):
        s = np.where(train & (wit != wit[q]), S[q], -np.inf)
        nn = np.argsort(-s)[:k]
        w = np.maximum(s[nn], 0) + 1e-6
        pred = float(np.median(y[nn])) if k > 1 else float(y[nn[0]])
        err.append(abs(pred - y[q]))
    err = np.array(err)
    return {"n": len(err), "mae_years": bootstrap_ci(err, wit),
            "median_ae": round(float(np.median(err)), 1),
            "within_25y": bootstrap_ci((err <= 25).astype(float), wit),
            "within_50y": round(float((err <= 50).mean()), 4)}


def linear_probe(items, E: EmbIndex, regression=False, C=1.0):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    ids, X = E.get([it["image_id"] for it in items])
    byid = {it["image_id"]: it for it in items}
    its = [byid[i] for i in ids]
    folds = np.array([it["fold"] for it in its])
    wit = np.array([it.get("group", it["witness_id"]) for it in its])
    train_ok = np.array([it.get("trainable", True) for it in its])
    y = np.array([it["label"] for it in its], dtype=float if regression else object)
    pred = np.empty(len(its), dtype=object)
    for f in sorted(set(folds)):
        tr = (folds != f) & train_ok
        te = folds == f
        if regression:
            sc = StandardScaler().fit(X[tr]); m = Ridge(alpha=10.0).fit(sc.transform(X[tr]), y[tr])
        else:
            if len(set(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict(sc.transform(X[te]))
    ok = np.array([p is not None for p in pred])
    if regression:
        err = np.abs(pred[ok].astype(float) - y[ok].astype(float))
        return {"n": int(ok.sum()), "mae_years": bootstrap_ci(err, wit[ok]),
                "within_25y": bootstrap_ci((err <= 25).astype(float), wit[ok])}
    corr = (pred[ok] == y[ok]).astype(float)
    return {"n": int(ok.sum()), "top1": bootstrap_ci(corr, wit[ok]),
            "macro_f1": round(macro_f1(list(y[ok]), list(pred[ok])), 4)}


def retrieval(items, gallery_ids, E: EmbIndex):
    gids, G = E.get(gallery_ids)
    gpos = {g: k for k, g in enumerate(gids)}
    qids, Q = E.get([it["image_id"] for it in items])
    byid = {it["image_id"]: it for it in items}
    ranks, wit, views = [], [], []
    S = Q @ G.T
    for qi, q in enumerate(qids):
        tgt = byid[q]["label"]
        if tgt not in gpos:
            continue
        r = int((S[qi] > S[qi, gpos[tgt]]).sum()) + 1
        ranks.append(r); wit.append(byid[q].get("group", byid[q]["witness_id"])); views.append(byid[q].get("view"))
    ranks = np.array(ranks)
    out = {"n": len(ranks), "gallery": len(gids),
           "R@1": bootstrap_ci((ranks <= 1).astype(float), wit),
           "R@10": bootstrap_ci((ranks <= 10).astype(float), wit),
           "MRR": round(float((1.0 / ranks).mean()), 4)}
    for v in sorted(set(views)):
        m = np.array(views) == v
        out[f"R@1[{v}]"] = round(float((ranks[m] <= 1).mean()), 4)
    return out


def evaluate_all(emb_sets: dict, split_dir: Path, probes=True) -> dict:
    T = {n: load_task(split_dir, n) for n in ("T1_seal_sovereign", "T1o_seal_open_set", "T2_doc_date",
                                                "T3_doc_type", "T4_doc_sovereign", "T5_detail_to_recto")}
    res = {}
    for key, (ids, X) in emb_sets.items():
        E = EmbIndex(ids, X)
        r = {"dim": int(X.shape[1])}
        jobs = [("T1_knn", lambda: knn_classify(T["T1_seal_sovereign"][0], E)[0]),
                ("T1o_open_set", lambda: open_set(T["T1_seal_sovereign"][0], T["T1o_seal_open_set"][0], E)),
                ("T2_knn", lambda: knn_regress(T["T2_doc_date"][0], E)),
                ("T3_knn", lambda: knn_classify(T["T3_doc_type"][0], E)[0]),
                ("T4_knn", lambda: knn_classify(T["T4_doc_sovereign"][0], E)[0]),
                ("T5_retrieval", lambda: retrieval(T["T5_detail_to_recto"][0], T["T5_detail_to_recto"][1]["gallery"], E))]
        if probes:
            jobs += [("T1_probe", lambda: linear_probe(T["T1_seal_sovereign"][0], E)),
                     ("T2_probe", lambda: linear_probe(T["T2_doc_date"][0], E, regression=True)),
                     ("T3_probe", lambda: linear_probe(T["T3_doc_type"][0], E)),
                     ("T4_probe", lambda: linear_probe(T["T4_doc_sovereign"][0], E))]
        for name, fn in jobs:
            try:
                r[name] = fn()
            except Exception as e:  # tâche non évaluable sur ce jeu (ex. sous-ensemble)
                r[name] = {"error": repr(e)[:200]}
        res[key] = r
        print(key, json.dumps({k: (v.get("top1_knn") or v.get("mae_years") or v.get("auroc") or v.get("R@1") or v.get("top1"))
                               for k, v in r.items() if isinstance(v, dict)}), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--splits", default="evaluation/splits")
    ap.add_argument("--out", default="evaluation/results/e1_baselines.json")
    ap.add_argument("--no-probes", action="store_true")
    a = ap.parse_args(argv)
    sets = load_embeddings(Path(a.emb_dir))
    res = evaluate_all(sets, Path(a.splits), probes=not a.no_probes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
