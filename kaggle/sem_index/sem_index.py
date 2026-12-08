# FICHIER ENGENDRÉ par kaggle/sem_index/package.py — ne pas modifier à la main.
# Source : src/karolin/knowledge/semantic.py + kaggle/sem_index/runner.py
"""Index sémantique multilingue de la littérature (pour le contrôle de nouveauté par le sens).

Le contrôle lexical (`novelty`) ne voit pas une idée formulée autrement ou dans une autre langue.
Cet index plonge chaque passage de la littérature pondérée (corpus v1, segments de poids > 0) dans
un espace multilingue (intfloat/multilingual-e5-base, licence MIT, 768 dimensions ; choix : evaluation/knowledge/semantic_probe.json) ; une
hypothèse est plongée de même et comparée par cosinus.

Découpage : chaque segment du corpus (une plage de pages d'une publication) est coupé en morceaux
d'environ `CHUNK_WORDS` mots (sans la ligne d'en-tête bibliographique) ; un morceau est désigné par
(id du segment, rang, mot de début). Le calcul des plongements se fait sur un noyau Kaggle CPU
(`kaggle/sem_index`, aucun quota d'accélérateur) ; la requête se calcule ici, sur CPU.

Sorties locales (hors dépôt) : `data/knowledge/sem_index/{emb.npy, chunks.jsonl, MANIFEST.json}`.
"""
from __future__ import annotations

import json
from pathlib import Path

MODEL = "intfloat/multilingual-e5-base"
MODEL_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"   # figée le 2026-12-08 : ré-encodage local à cette révision
# identique (cosinus 1,00000 sur 24 morceaux tirés au hasard) aux vecteurs des fragments s0/s1, calculés sans révision figée
CHUNK_WORDS = 160
MAX_TOKENS = 256


def chunks_of(rec: dict, words: int = CHUNK_WORDS):
    """(rang, mot de début, texte) des morceaux d'un segment de littérature (en-tête exclu)."""
    text = rec.get("text") or ""
    body = text.split("\n", 1)[1] if "\n" in text else text
    toks = body.split()
    for k, start in enumerate(range(0, len(toks), words)):
        piece = toks[start:start + words]
        if len(piece) >= 20:
            yield k, start, " ".join(piece)


def eligible(rec: dict) -> bool:
    return rec.get("kind") == "littérature" and (rec.get("weight") is None or rec.get("weight", 0) > 0)


class Encoder:
    def __init__(self, model: str = MODEL, revision: str | None = MODEL_REVISION, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision).eval()

    def encode(self, texts: list[str], prefix: str) -> "np.ndarray":
        import numpy as np
        import torch
        batch = self.tok([f"{prefix}: {t}" for t in texts], max_length=MAX_TOKENS, padding=True, truncation=True,
                         return_tensors="pt")
        with torch.inference_mode():
            out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(out.dtype)
        emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.numpy().astype(np.float32)



ROOT = Path.cwd()
# ---------------------------------------------------------------------------- exécution Kaggle (CPU)
# Ajouté par kaggle/sem_index/package.py après le code de karolin.knowledge.semantic.
# Noyau CPU : aucun quota d'accélérateur. Entrée : jeu privé karolin-text-v1 (monté). Internet : téléchargement
# du modèle public intfloat/multilingual-e5-small (MIT, révision figée) ; rien n'est envoyé.
import glob as _glob
import hashlib as _hashlib
import os as _os
import time as _time

import numpy as _np

SMOKE = _os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() and not SMOKE else ROOT / "data" / "knowledge" / "sem_index_smoke"
BUDGET_S = float(_os.environ.get("KAROLIN_BUDGET_H", "10.5")) * 3600
BATCH = 64
SERIES = _os.environ.get("KAROLIN_SERIES", "base")     # remplacé par package.py : "base" (s0, s1) ou "c" (suite c0…c3)
SHARD = int(_os.environ.get("KAROLIN_SHARD", "0"))   # remplacé par package.py dans chaque dossier de noyau
NSHARDS = {"base": 2, "c": 4}[SERIES]
# Série « c » : reprise après les fragments de base, arrêtés par le budget le 2026-12-07. Chaque fragment de base a
# indexé un PRÉFIXE EXACT de sa suite de segments (vérifié localement) ; on saute ce préfixe (jusqu'au dernier
# segment indexé inclus) et on répartit le reste sur quatre fragments par un hachage salé « c: ».
BASE_LAST = {0: "lit:pub:iavol:lecomptedesrecet00char:332-332", 1: "lit:pub:iavol:monumentagerma02geseuoft:942-942"}
_base_passed = {0: False, 1: False}


def _h(s: str) -> int:
    return int(_hashlib.sha1(s.encode()).hexdigest(), 16)


def in_shard(seg_id: str) -> bool:
    if SERIES == "base":
        return _h(seg_id) % NSHARDS == SHARD
    b = _h(seg_id) % 2
    if not _base_passed[b]:
        if seg_id == BASE_LAST[b]:
            _base_passed[b] = True
        return False                      # déjà indexé par le fragment de base b
    return _h("c:" + seg_id) % NSHARDS == SHARD


def find_corpus() -> Path:
    if SMOKE:
        return Path(_os.environ.get("KAROLIN_DATA", str(ROOT / "data" / "training" / "text_v1")))
    for m in _glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True):
        if Path(m).with_name("train.jsonl").exists():
            return Path(m).parent
    raise SystemExit("corpus v1 introuvable dans /kaggle/input")


def kaggle_main() -> None:
    t0 = _time.time()
    data = find_corpus()
    man = json.loads((data / "MANIFEST.json").read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    enc = Encoder(threads=_os.cpu_count())
    meta_f = (WORK / "chunks.jsonl").open("w", encoding="utf-8")
    parts, buf_txt, buf_meta, n = [], [], [], 0
    limit = 300 if SMOKE else None
    stopped = None

    def flush():
        nonlocal buf_txt, buf_meta
        if buf_txt:
            parts.append(enc.encode(buf_txt, "passage").astype(_np.float16))
            for m in buf_meta:
                meta_f.write(json.dumps(m, ensure_ascii=False) + "\n")
            buf_txt, buf_meta = [], []

    # deux passes : cœur et pertinent d'abord, puis périphérique (l'index partiel reste le plus utile)
    passes = [("train", {"coeur", "pertinent", None}), ("val", {"coeur", "pertinent", None}), ("test", {"coeur", "pertinent", None}),
              ("train", {"peripherique"}), ("val", {"peripherique"}), ("test", {"peripherique"})]
    for split, tiers in passes:
        with (data / f"{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if not eligible(rec) or rec.get("relevance") not in tiers or not in_shard(rec["id"]):
                    continue
                ref = rec.get("ref") or {}
                for k, start, text in chunks_of(rec):
                    buf_txt.append(text)
                    buf_meta.append({"id": rec["id"], "k": k, "start": start, "split": split,
                                     "publication_id": ref.get("publication_id"), "pages": ref.get("pages"),
                                     "relevance": rec.get("relevance")})
                    n += 1
                    if len(buf_txt) >= BATCH:
                        flush()
                        if n % (BATCH * 200) == 0:
                            print(f"{n} morceaux, {_time.time() - t0:.0f}s", flush=True)
                if (limit and n >= limit) or _time.time() - t0 > BUDGET_S:
                    stopped = "limite de test" if limit and n >= limit else "budget"
                    break
        if stopped:
            break
    flush()
    meta_f.close()
    emb = _np.concatenate(parts) if parts else _np.zeros((0, 768), _np.float16)
    _np.save(WORK / "emb.npy", emb)
    if SERIES == "c" and not stopped and not all(_base_passed.values()):
        raise SystemExit(f"reprise impossible : fin des fragments de base non retrouvée {_base_passed}")
    out = {"series": SERIES, "shard": SHARD, "nshards": NSHARDS, "base_last": BASE_LAST if SERIES == "c" else None, "model": MODEL, "revision": MODEL_REVISION, "chunk_words": CHUNK_WORDS, "max_tokens": MAX_TOKENS,
           "chunks": int(emb.shape[0]), "dim": int(emb.shape[1]) if emb.size else 768,
           "model_revision_used": MODEL_REVISION or getattr(enc.model.config, "_commit_hash", None),
           "corpus_train_sha256": man["files"]["train"]["sha256"], "stopped": stopped,
           "seconds": round(_time.time() - t0, 1),
           "emb_sha256": _hashlib.sha256((WORK / "emb.npy").read_bytes()).hexdigest(),
           "chunks_sha256": _hashlib.sha256((WORK / "chunks.jsonl").read_bytes()).hexdigest()}
    (WORK / "MANIFEST.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    kaggle_main()
