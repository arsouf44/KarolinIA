"""Quasi-doublons entre publications de la mémoire exacte (même texte sous plusieurs identifiants,
article contenu dans un volume, même ouvrage numérisé deux fois).

Signature : bardeaux de 8 mots (texte replié en minuscules sans ponctuation), présélection par
échantillon minimal (400 plus petits hachages), puis taux d'inclusion |A∩B| / min(|A|,|B|).
Les paires d'inclusion ≥ seuil (0,5) sont réunies (union-find) : le corpus d'entraînement place un
groupe entier dans une seule partition (pas de fuite train/val/test par un double numérique).

Sortie : research/training/near_duplicates.jsonl (paires) et un résumé.
Usage : python -m karolin.training.near_dups [--db knowledge/karolin.db] [--min 0.5]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def shingles(text: str, n: int = 8) -> set:
    w = re.sub(r"[^a-z]+", " ", text.lower()).split()
    return {hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:12] for i in range(max(0, len(w) - n))}


def pairs(con: sqlite3.Connection, min_cont: float = 0.5, sample: int = 400) -> list[dict]:
    sig = {}
    for pid, in con.execute("SELECT DISTINCT publication_id FROM literature_page"):
        txt = " ".join(t for (t,) in con.execute("SELECT text FROM literature_page WHERE publication_id=? ORDER BY page", (pid,)))
        sh = shingles(txt)
        if len(sh) >= 400:
            sig[pid] = (set(sorted(sh)[:sample]), sh)
    idx = collections.defaultdict(set)
    for pid, (mh, _) in sig.items():
        for h in mh:
            idx[h].add(pid)
    cand = set()
    for ps in idx.values():
        if 1 < len(ps) < 50:
            ps = sorted(ps)
            cand |= {(ps[i], ps[j]) for i in range(len(ps)) for j in range(i + 1, len(ps))}
    out = []
    for a, b in sorted(cand):
        A, B = sig[a][1], sig[b][1]
        c = len(A & B) / min(len(A), len(B))
        if c >= min_cont:
            out.append({"a": a, "b": b, "containment": round(c, 4), "shingles_a": len(A), "shingles_b": len(B)})
    return out


def groups(pair_list: list[dict]) -> dict:
    """Représentant (plus petit identifiant) du groupe de chaque publication reliée."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in pair_list:
        ra, rb = find(p["a"]), find(p["b"])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {x: find(x) for x in parent}


def load_groups(path: Path) -> dict:
    return groups([json.loads(l) for l in path.open(encoding="utf-8")]) if path and path.exists() else {}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--min", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "research" / "training" / "near_duplicates.jsonl"))
    a = ap.parse_args(argv)
    P = pairs(sqlite3.connect(a.db), a.min)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for p in P:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    G = groups(P)
    print(json.dumps({"pairs": len(P), "publications_in_groups": len(G), "groups": len(set(G.values()))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
