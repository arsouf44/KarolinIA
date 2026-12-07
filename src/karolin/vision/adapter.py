"""KAROLIN-Adapter v0 — projection métrique multi-tâche apprise sur des représentations gelées.

Formulation (voir ARCHITECTURE.md §3.2) :
  z  = [ n(f_cls) ; n(f_avg) ]  (concaténation, éventuellement de plusieurs fondations), n = L2
  g(z) = n( W2 · GELU(LN(W1 z)) + P z )              ∈ S^{m-1}
  s_ij = <g(z_i), g(z_j)> / τ
Pertes (masquées quand l'étiquette manque) :
  L_cat  : SupCon groupé — positifs = même étiquette ET groupe d'indépendance différent ;
           les paires du même groupe (même témoin / même photographie) sont exclues des
           positifs ET des négatifs : on apprend la catégorie, pas l'identité d'instance.
  L_time : contraste temporel doux — cible q_ij ∝ exp(-|y_i - y_j| / σ) sur les autres groupes ;
           L = KL(q_i || softmax_j s_ij) : la géométrie reflète la proximité chronologique.
  L_inst : InfoNCE inter-vues — vue de détail (sceau, verso) ↔ recto du même témoin.
  L = Σ_t λ_t L_t
Évaluation : validation croisée groupée (5 plis) ; la projection du pli f n'a jamais vu les groupes
du pli f ; la même procédure avec g = identité donne la baseline gelée (protocole identique).
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n_np(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class Adapter(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 1024, d_out: int = 512, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d_in)
        self.w1 = nn.Linear(d_in, d_hidden)
        self.w2 = nn.Linear(d_hidden, d_out)
        self.p = nn.Linear(d_in, d_out, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, z):
        h = self.w2(self.drop(F.gelu(self.w1(self.ln(z)))))
        return F.normalize(h + self.p(z), dim=-1)


def supcon_grouped(e, labels, groups, tau):
    """labels: LongTensor (-1 = manquant) ; groups: LongTensor."""
    valid = labels >= 0
    if valid.sum() < 2:
        return e.new_zeros(())
    e, labels, groups = e[valid], labels[valid], groups[valid]
    s = e @ e.T / tau
    other = groups[:, None] != groups[None, :]
    pos = (labels[:, None] == labels[None, :]) & other
    s = s.masked_fill(~other, -1e9)
    logp = s - torch.logsumexp(s, dim=1, keepdim=True)
    npos = pos.sum(1)
    keep = npos > 0
    if keep.sum() == 0:
        return e.new_zeros(())
    return -((logp * pos).sum(1)[keep] / npos[keep]).mean()


def temporal_soft(e, years, groups, tau, sigma):
    valid = years > 0
    if valid.sum() < 3:
        return e.new_zeros(())
    e, years, groups = e[valid], years[valid].float(), groups[valid]
    s = e @ e.T / tau
    other = groups[:, None] != groups[None, :]
    s = s.masked_fill(~other, -1e9)
    q = torch.exp(-(years[:, None] - years[None, :]).abs() / sigma).masked_fill(~other, 0)
    q = q / q.sum(1, keepdim=True).clamp_min(1e-8)
    logp = s - torch.logsumexp(s, dim=1, keepdim=True)
    return -(q * logp).sum(1).mean()


def instance_infonce(e, pair_a, pair_b, tau):
    if len(pair_a) == 0:
        return e.new_zeros(())
    a, b = e[pair_a], e[pair_b]
    s = a @ b.T / tau
    t = torch.arange(len(pair_a), device=s.device)       # cible sur le même appareil que les scores (GPU)
    return 0.5 * (F.cross_entropy(s, t) + F.cross_entropy(s.T, t))


@dataclass
class TrainCfg:
    d_hidden: int = 1024
    d_out: int = 512
    tau: float = 0.07
    sigma_years: float = 25.0
    lr: float = 1e-3
    wd: float = 1e-2
    epochs: int = 60
    batch: int = 512
    lam_sov: float = 1.0
    lam_type: float = 0.5
    lam_time: float = 1.0
    lam_inst: float = 0.5
    seed: int = 0


def train_adapter(Z, sov, typ, years, groups, inst_pairs, train_mask, cfg: TrainCfg, log=None, domains=None):
    """domains : tableau d'entiers ; la perte temporelle est calculée à l'intérieur de chaque domaine."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    Zt = torch.from_numpy(Z)
    sov_t, typ_t = torch.from_numpy(sov), torch.from_numpy(typ)
    yr_t, gr_t = torch.from_numpy(years), torch.from_numpy(groups)
    dm_t = torch.from_numpy(domains if domains is not None else np.zeros(len(Z), dtype=np.int64))
    idx_train = np.where(train_mask)[0]
    pairs = [(a, b) for a, b in inst_pairs if train_mask[a] and train_mask[b]]
    m = Adapter(Z.shape[1], cfg.d_hidden, cfg.d_out)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps_per_epoch = max(1, math.ceil(len(idx_train) / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)
    hist = []
    for ep in range(cfg.epochs):
        m.train()
        perm = rng.permutation(idx_train)
        tot = defaultdict(float)
        for k in range(steps_per_epoch):
            b = perm[k * cfg.batch:(k + 1) * cfg.batch]
            # ajouter des paires inter-vues dont un élément est dans le lot
            bset = set(b.tolist())
            bp = [(a, c) for a, c in pairs if a in bset or c in bset][:256]
            extra = sorted({x for p in bp for x in p} - bset)
            b = np.concatenate([b, np.array(extra, dtype=int)]) if extra else b
            pos = {int(x): i for i, x in enumerate(b)}
            e = m(Zt[b])
            l_sov = supcon_grouped(e, sov_t[b], gr_t[b], cfg.tau)
            l_typ = supcon_grouped(e, typ_t[b], gr_t[b], cfg.tau)
            l_time = e.new_zeros(())
            db = dm_t[b]
            for dval in torch.unique(db):
                mk = db == dval
                l_time = l_time + temporal_soft(e[mk], yr_t[b][mk], gr_t[b][mk], cfg.tau, cfg.sigma_years)
            pa = torch.tensor([pos[a] for a, c in bp], dtype=torch.long)
            pb = torch.tensor([pos[c] for a, c in bp], dtype=torch.long)
            l_inst = instance_infonce(e, pa, pb, cfg.tau)
            loss = cfg.lam_sov * l_sov + cfg.lam_type * l_typ + cfg.lam_time * l_time + cfg.lam_inst * l_inst
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            for n_, v in (("loss", loss), ("sov", l_sov), ("type", l_typ), ("time", l_time), ("inst", l_inst)):
                tot[n_] += float(v) / steps_per_epoch
        hist.append({"epoch": ep, **{k: round(v, 4) for k, v in tot.items()}})
        if log and (ep % 10 == 0 or ep == cfg.epochs - 1):
            log(hist[-1])
    m.eval()
    return m, hist


@torch.no_grad()
def embed(m, Z):
    return m(torch.from_numpy(Z)).numpy() if m is not None else l2n_np(Z)


# ------------------------------------------------------------------ évaluation au protocole identique
def knn_cls_eval(E, labels, groups, trainable, qmask, k=5):
    S = E @ E.T
    c1, ck, g_out = [], [], []
    for q in np.where(qmask & (labels != None))[0]:  # noqa: E711
        allowed = trainable & (groups != groups[q]) & (labels != None)  # noqa: E711
        s = np.where(allowed, S[q], -np.inf)
        order = np.argsort(-s)[:k]
        order = order[np.isfinite(s[order])]
        if len(order) == 0:
            continue
        c1.append(int(labels[order[0]] == labels[q]))
        votes = defaultdict(float)
        for j in order:
            votes[labels[j]] += s[j]
        ck.append(int(max(votes, key=votes.get) == labels[q]))
        g_out.append(groups[q])
    return np.array(c1), np.array(ck), np.array(g_out)


def knn_year_eval(E, years, groups, trainable, qmask, k=5):
    S = E @ E.T
    err, g_out = [], []
    for q in np.where(qmask & (years > 0))[0]:
        allowed = trainable & (groups != groups[q]) & (years > 0)
        s = np.where(allowed, S[q], -np.inf)
        nn_ = np.argsort(-s)[:k]
        err.append(abs(float(np.median(years[nn_])) - years[q])); g_out.append(groups[q])
    return np.array(err), np.array(g_out)


def retrieval_eval(E, pairs_q_to_t, gallery_idx, qmask):
    G = E[gallery_idx]
    gpos = {g: i for i, g in enumerate(gallery_idx)}
    ranks = []
    for q, t in pairs_q_to_t:
        if not qmask[q] or t not in gpos:
            continue
        s = G @ E[q]
        ranks.append(int((s > s[gpos[t]]).sum()) + 1)
    return np.array(ranks)


def boot(vals, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals, groups = np.asarray(vals, float), np.asarray(groups)
    ug = np.unique(groups)
    if len(ug) == 0:
        return None
    by = {g: np.where(groups == g)[0] for g in ug}
    st = [vals[np.concatenate([by[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return [round(float(vals.mean()), 4), round(float(np.percentile(st, 2.5)), 4), round(float(np.percentile(st, 97.5)), 4)]
