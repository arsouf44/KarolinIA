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


# ----------------------------------------------------------------------------- assemblage des tranches Kaggle
def _order(x):
    return (x[1].get("series", "base") != "base", x[1]["shard"])


def merge_shards(dirs: list[Path], out: Path = INDEX, corpus_sha256: str | None = None, allow_partial: bool = False) -> dict:
    """Réunit les tranches produites par les noyaux `karolin-semantic-index-s{n}` en un seul index local.
    Contrôles : empreintes SHA-256 des fichiers de chaque tranche, même modèle et même découpage, une tranche par
    numéro, nombre de vecteurs = nombre de morceaux, corpus d'origine identique (et égal à `corpus_sha256` s'il
    est donné). Une tranche arrêtée par le budget de temps est signalée : l'index est alors PARTIEL."""
    import hashlib
    import numpy as np
    mans = []
    for d in dirs:
        d = Path(d)
        m = json.loads((d / "MANIFEST.json").read_text())
        for f, key in (("emb.npy", "emb_sha256"), ("chunks.jsonl", "chunks_sha256")):
            h = hashlib.sha256((d / f).read_bytes()).hexdigest()
            if h != m[key]:
                raise ValueError(f"{d}/{f} : empreinte {h[:12]}… différente du manifeste {m[key][:12]}…")
        mans.append((d, m))
    # séries : « base » (s0, s1) puis « c » (reprise c0…c3 après les fragments de base) ; chaque série complète
    series: dict[str, list[dict]] = {}
    for _, m in mans:
        series.setdefault(m.get("series", "base"), []).append(m)
    for name, ms in series.items():
        shards = sorted(m["shard"] for m in ms)
        nsh = {m["nshards"] for m in ms}
        if len(nsh) != 1 or len(set(shards)) != len(shards):
            raise ValueError(f"série {name} : tranches incohérentes {shards}, nshards {nsh}")
        if not allow_partial and shards != list(range(nsh.pop())):
            raise ValueError(f"série {name} : tranches manquantes {shards}")
    for key in ("model", "chunk_words", "max_tokens", "corpus_train_sha256"):
        vals = {m[key] for _, m in mans}
        if len(vals) != 1:
            raise ValueError(f"tranches de {key} différents : {vals}")
    if corpus_sha256 and mans[0][1]["corpus_train_sha256"] != corpus_sha256:
        raise ValueError("index calculé sur un autre corpus que le corpus local")
    out.mkdir(parents=True, exist_ok=True)
    embs, n_chunks = [], 0
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as fo:
        seen: set = set()
        for d, m in sorted(mans, key=_order):
            e = np.load(d / "emb.npy")
            lines = (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if e.shape[0] != len(lines) or e.shape[0] != m["chunks"]:
                raise ValueError(f"{d} : {e.shape[0]} vecteurs pour {len(lines)} morceaux")
            for line in lines:
                c = json.loads(line)
                key = (c["id"], c["k"])
                if key in seen:
                    raise ValueError(f"{d} : morceau {key} déjà présent dans une autre tranche")
                seen.add(key)
            embs.append(e)
            for line in lines:
                fo.write(line + "\n")
            n_chunks += len(lines)
    emb = np.concatenate(embs)
    np.save(out / "emb.npy", emb)
    res = {"model": mans[0][1]["model"], "revision": next((m.get("model_revision_used") for _, m in mans if m.get("model_revision_used")), None),
           "chunk_words": mans[0][1]["chunk_words"], "max_tokens": mans[0][1]["max_tokens"],
           "corpus_train_sha256": mans[0][1]["corpus_train_sha256"], "chunks": n_chunks, "dim": int(emb.shape[1]),
           "shards": [{"series": m.get("series", "base"), "shard": m["shard"], "chunks": m["chunks"], "stopped": m.get("stopped"),
                       "seconds": m.get("seconds"), "emb_sha256": m["emb_sha256"]} for _, m in sorted(mans, key=_order)],
           # base arrêtée par le budget : complétée par la série c ; l'index n'est complet que si toute la série c a fini
           "partiel": any(m.get("stopped") for m in series["c" if "c" in series else "base"]),
           "emb_sha256": hashlib.sha256((out / "emb.npy").read_bytes()).hexdigest(),
           "chunks_sha256": hashlib.sha256((out / "chunks.jsonl").read_bytes()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(res, indent=1))
    _cache.clear()
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="index sémantique : assemblage des tranches et requête")
    ap.add_argument("--merge", nargs="+", help="dossiers des tranches téléchargées (MANIFEST.json, emb.npy, chunks.jsonl)")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--query")
    a = ap.parse_args()
    if a.merge:
        man = ROOT / "research" / "training" / "text_v1_manifest.json"
        sha = json.loads(man.read_text())["files"]["train"]["sha256"] if man.exists() else None
        print(json.dumps(merge_shards([Path(d) for d in a.merge], corpus_sha256=sha, allow_partial=a.allow_partial), indent=1))
    if a.query:
        print(json.dumps(semantic_neighbors(a.query, 5), ensure_ascii=False, indent=1))
