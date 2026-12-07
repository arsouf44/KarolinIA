"""Filtre appris des questions ouvertes : un passage relevé par indices lexicaux énonce-t-il vraiment une question,
un débat ou une anomalie du domaine (actes, sceaux, chancellerie, écritures) ?

Le relevé lexical (`scan`) a une précision de 0,55. Les plongements multilingues e5 (requête) de chaque extrait
portent bien la « formulation du doute » ; une régression logistique apprise sur 146 extraits annotés
(120 de `evaluation/knowledge/open_questions_train.jsonl` + 26 de calibration) les départage. Choix C = 30,
seuil 0,6 par validation croisée (F0,5) ; mesure unique sur les 40 extraits de test jamais utilisés : précision
0,74 [0,54–0,88], rappel 0,77 (relevé brut 0,55). Annotations faites par Claude, non relues par un spécialiste.

Écrit la colonne `score_pertinence` de `lit_open_question`. Usage : python -m karolin.knowledge.oq_filter
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
GOLD = ROOT / "evaluation" / "knowledge" / "open_questions_gold.jsonl"
TRAIN = ROOT / "evaluation" / "knowledge" / "open_questions_train.jsonl"
CACHE = ROOT / "data" / "knowledge" / "oq_emb.npy"
RESULT = ROOT / "evaluation" / "knowledge" / "open_questions_filter.json"
C, THRESHOLD = 30.0, 0.6


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def embeddings(snippets: list[str]):
    import numpy as np
    digest = hashlib.sha256("\n".join(snippets).encode()).hexdigest()
    meta = CACHE.with_suffix(".json")
    if CACHE.exists() and meta.exists() and json.loads(meta.read_text()).get("sha256") == digest:
        return np.load(CACHE)
    from karolin.knowledge.semantic import Encoder, MODEL
    enc = Encoder(threads=8)
    E = np.concatenate([enc.encode(snippets[i:i + 64], "query") for i in range(0, len(snippets), 64)])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(CACHE, E)
    meta.write_text(json.dumps({"sha256": digest, "model": MODEL, "n": len(snippets)}))
    return E


def build(db: Path = DB) -> dict:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    con = sqlite3.connect(db)
    rows = con.execute("SELECT id, publication_id, page, cue, snippet FROM lit_open_question ORDER BY id").fetchall()
    E = embeddings([r[4] or "" for r in rows])
    key = {(r[1], r[2], r[3]): k for k, r in enumerate(rows)}
    by_hash = {(r[1], r[2], r[3], hashlib.sha1((r[4] or "").encode()).hexdigest()[:16]): k for k, r in enumerate(rows)}
    labelled = {"entrainement": [], "calibration": [], "test": []}
    for path in (TRAIN, GOLD):
        for line in path.open(encoding="utf-8"):
            g = json.loads(line)
            k = by_hash.get((g["publication_id"], g["page"], g["cue"], g["snippet_sha1"])) if g.get("snippet_sha1") \
                else key.get((g["publication_id"], g["page"], g["cue"]))
            if k is not None:
                labelled[g["split"]].append((k, g["label"] == "pertinent"))
    train = labelled["entrainement"] + labelled["calibration"]
    clf = LogisticRegression(C=C, max_iter=10000).fit(E[[k for k, _ in train]], [y for _, y in train])
    scores = clf.predict_proba(E)[:, 1]
    cols = [r[1] for r in con.execute("PRAGMA table_info(lit_open_question)")]
    if "score_pertinence" not in cols:
        con.execute("ALTER TABLE lit_open_question ADD COLUMN score_pertinence REAL")
    con.executemany("UPDATE lit_open_question SET score_pertinence = ? WHERE id = ?",
                    [(round(float(s), 4), r[0]) for s, r in zip(scores, rows)])
    con.commit()
    test = labelled["test"]
    kept = [(k, y) for k, y in test if scores[k] >= THRESHOLD]
    tp = sum(y for _, y in kept)
    res = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
           "modele": "régression logistique sur plongements intfloat/multilingual-e5-base (préfixe query)",
           "C": C, "seuil": THRESHOLD, "choix": "validation croisée à 5 plis sur l'entraînement, critère F0,5",
           "entrainement": {"n": len(train), "pertinents": sum(y for _, y in train)},
           "test": {"n": len(test), "pertinents": sum(y for _, y in test), "gardes": len(kept), "justes": tp,
                    "precision": round(tp / len(kept), 3) if kept else None, "precision_ic95": _wilson(tp, len(kept)),
                    "rappel": round(tp / max(1, sum(y for _, y in test)), 3), "precision_releve_brut": 0.55},
           "registre": {"passages": len(rows), "probables": int((scores >= THRESHOLD).sum())},
           "annotation": "extraits annotés par Claude (critère : question, débat ou anomalie du domaine énoncés par "
                         "l'auteur ; transitions aussitôt résolues, hors-sujet et faux amis latins = bruit) ; non relus "
                         "par un spécialiste"}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=1))
