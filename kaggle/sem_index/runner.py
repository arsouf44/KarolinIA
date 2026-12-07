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
NSHARDS = 2
SHARD = int(_os.environ.get("KAROLIN_SHARD", "__SHARD__"))   # remplacé par package.py dans chaque dossier de noyau


def in_shard(seg_id: str) -> bool:
    return int(_hashlib.sha1(seg_id.encode()).hexdigest(), 16) % NSHARDS == SHARD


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
    out = {"shard": SHARD, "nshards": NSHARDS, "model": MODEL, "revision": MODEL_REVISION, "chunk_words": CHUNK_WORDS, "max_tokens": MAX_TOKENS,
           "chunks": int(emb.shape[0]), "dim": int(emb.shape[1]) if emb.size else 768,
           "model_revision_used": getattr(enc.model.config, "_commit_hash", None),
           "corpus_train_sha256": man["files"]["train"]["sha256"], "stopped": stopped,
           "seconds": round(_time.time() - t0, 1),
           "emb_sha256": _hashlib.sha256((WORK / "emb.npy").read_bytes()).hexdigest(),
           "chunks_sha256": _hashlib.sha256((WORK / "chunks.jsonl").read_bytes()).hexdigest()}
    (WORK / "MANIFEST.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    kaggle_main()
