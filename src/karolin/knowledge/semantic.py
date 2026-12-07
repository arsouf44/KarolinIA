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
MODEL_REVISION = None   # figée à l'exécution (révision relevée dans MANIFEST.json de l'index)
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


# ----------------------------------------------------------------------------- requête locale
ROOT = Path(__file__).resolve().parents[3]
INDEX = ROOT / "data" / "knowledge" / "sem_index"
CORPUS = ROOT / "data" / "training" / "text_v1"
_cache: dict = {}


def _load():
    if "emb" in _cache:
        return _cache
    import numpy as np
    if not (INDEX / "emb.npy").exists():
        return None
    _cache["emb"] = np.load(INDEX / "emb.npy", mmap_mode="r")
    _cache["chunks"] = [json.loads(l) for l in (INDEX / "chunks.jsonl").open(encoding="utf-8")]
    _cache["enc"] = Encoder(threads=2)
    return _cache


def _segment_text(seg_id: str) -> str | None:
    """Texte d'un segment, relu dans le corpus local (index id → décalage construit à la demande)."""
    if "offsets" not in _cache:
        offs = {}
        for split in ("train", "val", "test"):
            p = CORPUS / f"{split}.jsonl"
            if not p.exists():
                continue
            with p.open("rb") as f:
                pos = 0
                for line in f:
                    i = line.find(b'"id": "')
                    if i >= 0:
                        j = line.find(b'"', i + 7)
                        offs[line[i + 7:j].decode()] = (split, pos)
                    pos += len(line)
        _cache["offsets"] = offs
    where = _cache["offsets"].get(seg_id)
    if not where:
        return None
    with (CORPUS / f"{where[0]}.jsonl").open("rb") as f:
        f.seek(where[1])
        return json.loads(f.readline())["text"]


def semantic_neighbors(claim: str, k: int = 10) -> dict:
    c = _load()
    if c is None:
        return {"available": False, "reason": "index sémantique absent (data/knowledge/sem_index) : noyau kaggle/sem_index"}
    import numpy as np
    q = c["enc"].encode([claim], "query")[0]
    emb = c["emb"]
    scores = np.empty(emb.shape[0], dtype=np.float32)
    step = 200_000
    for i in range(0, emb.shape[0], step):
        scores[i:i + step] = np.asarray(emb[i:i + step], dtype=np.float32) @ q
    top = np.argsort(-scores)[:k]
    out = []
    for i in top:
        ch = c["chunks"][int(i)]
        text = _segment_text(ch["id"])
        piece = None
        if text:
            body = text.split("\n", 1)[1] if "\n" in text else text
            toks = body.split()
            piece = " ".join(toks[ch["start"]:ch["start"] + CHUNK_WORDS])[:400]
        out.append({"segment": ch["id"], "publication_id": ch.get("publication_id"), "pages": ch.get("pages"),
                    "score": round(float(scores[i]), 4), "passage": piece})
    return {"available": True, "claim": claim, "model": MODEL, "neighbors": out}
