"""HTR dans le domaine : souscriptions royales du corpus Karolin, transcrites sur le site.

Vérité terrain : champ `transcription` des images « souscription » (site Karolin, instantané du
2026-12-06), transcription semi-diplomatique où l'éditeur met entre parenthèses les développements
d'abréviations et les signes non textuels — « sub(scripsi) », « (M) » (monogramme), « (chrisme) » —
et entre crochets les restitutions — « [Nan]techildae ». Ces parties ne sont pas lisibles comme
lettres sur le parchemin : elles sont retirées de la référence (`visible`). La comparaison se fait en
lettres de base (`karolin.htr.catmus_eval.norm_base`) : un modèle graphématique n'est pas pénalisé
pour un signe d'abréviation que l'éditeur a développé.

Images : fichier propre de la souscription (R2, lecture seule, URL publique) ou, à défaut, recadrage
dans l'image parente selon `crop_box_in_parent` (strate à part : le parent peut être « présumé »).
Témoins datés jusqu'en 1364 seulement. Aucun réglage sur ces images : jeu de test pur ; le mode
principal (page, segmentation automatique) est fixé avant la mesure, le mode ligne est secondaire.

Usage (interpréteur où Kraken est installé) :
    python -m karolin.htr.subscriptions_eval            → evaluation/results/htr_subscriptions.json
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
import sqlite3
import time
import urllib.request
from pathlib import Path

from karolin.htr.catmus_eval import edit_distance, norm_base, norm_graphematic

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
CACHE = ROOT / "data" / "htr" / "karolin_subscriptions"
OUT = ROOT / "evaluation" / "results" / "htr_subscriptions.json"
PREDS = ROOT / "data" / "htr" / "preds" / "karolin_subscriptions.jsonl"
R2_PUBLIC = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"
MAX_YEAR = 1364


def visible(transcription: str) -> str:
    t = re.sub(r"\([^)]*\)", " ", transcription or "")
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def items() -> list[dict]:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute("""SELECT i.id, i.witness_id, i.jpg_key, i.png_key, i.master_key, i.transcription, i.raw_json,
                                 w.year, w.sovereign_id
                          FROM image i JOIN witness w ON w.id = i.witness_id
                          WHERE i.view = 'souscription' AND i.transcription IS NOT NULL AND trim(i.transcription) != ''
                          ORDER BY i.id""").fetchall()
    out = []
    for r in rows:
        if not r["year"] or r["year"] > MAX_YEAR:
            continue
        ref = visible(r["transcription"])
        if len(norm_base(ref)) < 4:
            continue
        raw = json.loads(r["raw_json"] or "{}")
        key = r["jpg_key"] or r["master_key"] or r["png_key"]
        src, crop, parent = "fichier propre", None, None
        if not key and raw.get("crop_box_in_parent") and raw.get("crop_parent_presumed"):
            prow = con.execute("SELECT jpg_key, master_key, png_key FROM image WHERE id = ?",
                               (raw["crop_parent_presumed"],)).fetchone()
            pkey = prow and (prow["jpg_key"] or prow["master_key"] or prow["png_key"])
            if pkey:
                key, crop, parent = pkey, raw["crop_box_in_parent"], raw["crop_parent_presumed"]
                src = "recadrage dans l'image parente (présumée)"
        if not key:
            continue
        out.append({"image_id": r["id"], "witness_id": r["witness_id"], "year": r["year"],
                    "sovereign_id": r["sovereign_id"], "transcription": r["transcription"], "reference": ref,
                    "r2_key": key, "crop": crop, "parent": parent, "source": src})
    return out


def fetch(key: str) -> bytes:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / hashlib.sha256(key.encode()).hexdigest()[:20]
    if not p.exists():
        req = urllib.request.Request(R2_PUBLIC + key, headers={"User-Agent": "karolin-htr-eval"})
        with urllib.request.urlopen(req, timeout=120) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def word_recall(ref: str, pred: str) -> tuple[int, int]:
    rw = [w for w in norm_base(ref).split() if len(w) >= 3]
    pw = norm_base(pred).split()
    hit = sum(1 for w in rw if any(edit_distance(w, p) <= max(1, len(w) // 5) for p in pw))
    return hit, len(rw)


def run() -> dict:
    from PIL import Image
    from karolin.htr import read as R
    import tempfile
    its = items()
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["image_id"]: json.loads(l) for l in PREDS.open()} if PREDS.exists() else {}
    with PREDS.open("a") as fh, tempfile.TemporaryDirectory() as d:
        for k, it in enumerate(its, 1):
            if it["image_id"] in done:
                continue
            try:
                im = Image.open(io.BytesIO(fetch(it["r2_key"])))
                im.load()
                if it["crop"]:
                    x0, y0, x1, y1 = it["crop"]
                    im = im.crop((x0, y0, x1, y1))
                path = Path(d) / "x.png"
                im.convert("RGB").save(path)
                rec = dict(it)
                for mode, line in (("page", False), ("ligne", True)):
                    t0 = time.time()
                    res = R._read_local(path, line)
                    rec[f"pred_{mode}"] = " ".join(l["text"] for l in res.get("lines", []))
                    rec[f"conf_{mode}"] = [l["confidence"] for l in res.get("lines", [])]
                    rec[f"seconds_{mode}"] = round(time.time() - t0, 2)
            except Exception as e:  # image illisible ou absente : consigné, jamais remplacé
                rec = dict(it, error=f"{type(e).__name__}: {e}"[:300])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[it["image_id"]] = rec
            print(f"{k}/{len(its)} {it['image_id']}", flush=True)
    return summarize([done[i["image_id"]] for i in its if i["image_id"] in done])


def _bootstrap(recs: list[dict], key: str, n: int = 2000) -> list[float]:
    rnd = random.Random(20261207)
    vals = []
    for _ in range(n):
        s = [rnd.choice(recs) for _ in recs]
        e = sum(r[f"err_{key}"] for r in s)
        c = sum(r["chars"] for r in s)
        vals.append(e / c if c else 0.0)
    vals.sort()
    return [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)]


def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if "error" not in r]
    for r in ok:
        g = norm_base(r["reference"])
        r["chars"] = len(g)
        for mode in ("page", "ligne"):
            r[f"err_{mode}"] = edit_distance(norm_base(r[f"pred_{mode}"]), g)
            r[f"words_{mode}"] = word_recall(r["reference"], r[f"pred_{mode}"])

    def block(sub: list[dict]) -> dict:
        if not sub:
            return {"images": 0}
        out = {"images": len(sub), "chars": sum(r["chars"] for r in sub)}
        for mode in ("page", "ligne"):
            e = sum(r[f"err_{mode}"] for r in sub)
            h = sum(r[f"words_{mode}"][0] for r in sub)
            n = sum(r[f"words_{mode}"][1] for r in sub)
            out[mode] = {"cer_base": round(e / out["chars"], 4), "cer_base_ic95": _bootstrap(sub, mode),
                         "mots_retrouves": [h, n, round(h / n, 4) if n else None],
                         "lectures_exactes": sum(1 for r in sub if r[f"err_{mode}"] == 0),
                         "lectures_vides": sum(1 for r in sub if not norm_base(r[f"pred_{mode}"]))}
        return out

    by_century = {}
    for r in ok:
        by_century.setdefault(str((r["year"] - 1) // 100 + 1), []).append(r)
    res = {
        "jeu": "souscriptions royales transcrites (site Karolin, instantané 2026-12-06), témoins ≤ 1364",
        "reference": "transcription sans développements (parenthèses) ni restitutions (crochets), lettres de base",
        "moteur": {"kraken_model": "catmus-medieval-1.6.0.mlmodel",
                   "sha256": "227d10f15a936c2492105b7796a6152647c742f248af117856f417008eadbc9c"},
        "mode_principal": "page (segmentation blla), fixé avant la mesure",
        "images_retenues": len(recs), "erreurs_de_lecture_image": len(recs) - len(ok),
        "tout": block(ok),
        "fichier_propre": block([r for r in ok if r["source"] == "fichier propre"]),
        "recadrage_parent": block([r for r in ok if r["source"] != "fichier propre"]),
        "par_siecle": {k: block(v) for k, v in sorted(by_century.items(), key=lambda x: int(x[0]))},
        "exemples": [{"image_id": r["image_id"], "reference": r["reference"][:120], "page": r["pred_page"][:120],
                      "ligne": r["pred_ligne"][:120]} for r in ok[:12]],
        "predictions_sha256": hashlib.sha256(PREDS.read_bytes()).hexdigest() if PREDS.exists() else None,
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("images_retenues", "erreurs_de_lecture_image", "tout")}, ensure_ascii=False, indent=1))
