"""Localisation des photographies de sceaux dans les images entières du même acte.

Le manifeste (`data/manifests/images.jsonl`) n'a aucune boîte `crop_box_in_parent` pour les 541 vues
`sceau*` : on ignore où se trouve chaque sceau dans le recto, le verso, la vue d'ensemble ou le
fac-similé. Or toute observation doit porter des coordonnées dans le repère du master original
(règle 6), et une vue entière est souvent d'une définition bien supérieure à la vue de détail.

Méthode (déterministe, vérifiable) : points SIFT, appariement par test du rapport de Lowe,
similitude (rotation + échelle + translation) estimée par RANSAC, puis contrôle photométrique :
corrélation normalisée (NCC) entre la vue de détail et la région correspondante rééchantillonnée.
  - NCC ≥ 0,90 et échelle cohérente : « recadrage » (la vue de détail est tirée de cette image) ;
  - sinon, si l'appariement géométrique est solide : « même objet, autre prise de vue » ;
  - sinon : aucune localisation (jamais de boîte devinée).
Toutes les boîtes sont exprimées en pixels du master original (pas de la copie de travail).

Usage :
  python -m karolin.vision.localize fetch          # télécharge (GET public R2, MD5 contrôlé) vues + parents
  python -m karolin.vision.localize run [--acts A,B]   # → research/vision/seal_localization.jsonl
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/manifests/images.jsonl"
CACHE = ROOT / "data/cache/images"
OUT = ROOT / "research/vision/seal_localization.jsonl"
R2 = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"
PARENT_VIEWS = ("recto", "verso", "facsimile", "vue", "musee")
VERSION = "loc-v1"
WORK_MAX = 5000          # côté max de la copie de travail du parent (SIFT, points non plafonnés)
CROP_MAX = 1200          # côté max de la copie de travail de la vue de détail
MIN_INLIERS = 20
NCC_CROP = 0.90


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def plan(rows: list[dict]) -> list[tuple[dict, list[dict]]]:
    """(vue de sceau, parents candidats du même acte), dans l'ordre du manifeste."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["act_id"]].append(r)
    out = []
    for r in rows:
        if r["view"].startswith("sceau") and r.get("master_format"):
            ps = [p for p in by[r["act_id"]] if p["view"] in PARENT_VIEWS and p.get("master_format")]
            out.append((r, ps))
    return out


def local_path(r: dict) -> Path:
    return CACHE / r["files"][r["master_format"]]["r2_key"]


def fetch_one(r: dict) -> tuple[str, str]:
    from karolin.sources.readonly_http import request
    f = r["files"][r["master_format"]]
    p = local_path(r)
    if p.exists() and p.stat().st_size == f["bytes"]:
        return r["image_id"], "déjà là"
    st, _, body = request(R2 + f["r2_key"], "GET", timeout=120)
    if st != 200:
        return r["image_id"], f"HTTP {st}"
    if f.get("md5") and hashlib.md5(body).hexdigest() != f["md5"]:
        return r["image_id"], "MD5 faux"
    if len(body) != f["bytes"]:          # envoi en plusieurs parties (ETag « -n ») : MD5 absent, taille contrôlée
        return r["image_id"], "taille fausse"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part"); tmp.write_bytes(body); tmp.rename(p)
    return r["image_id"], "ok"


def fetch(pairs, workers: int = 8) -> collections.Counter:
    need = {}
    for s, ps in pairs:
        for r in [s, *ps]:
            need[r["image_id"]] = r
    c = collections.Counter()
    with cf.ThreadPoolExecutor(workers) as ex:
        for iid, st in ex.map(fetch_one, need.values()):
            c[st] += 1
            if st not in ("ok", "déjà là"):
                print("ÉCHEC", iid, st, flush=True)
    return c


def read_gray(p: Path, max_side: int) -> tuple[np.ndarray, float]:
    """Image en niveaux de gris réduite à max_side ; renvoie (image, facteur master→travail)."""
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(p)
    im = im.convert("L")
    w, h = im.size
    f = min(1.0, max_side / max(w, h))
    if f < 1.0:
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    a = np.asarray(im)
    return cv2.createCLAHE(2.0, (8, 8)).apply(a), f


_SIFT = None


def features(a: np.ndarray):
    """Points SIFT non plafonnés : plafonnés à 8 000, ceux du parent se concentrent sur l'écriture et
    manquent le sceau (Gérone : 14 appariements plafonné, 1 511 non plafonné)."""
    import cv2
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=0)
    return _SIFT.detectAndCompute(a, None)


def match(crop: np.ndarray, kc, dc, par: np.ndarray, kp, dp) -> dict | None:
    import cv2
    if dc is None or dp is None or len(kc) < 8 or len(kp) < 8:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, dp, k=2)
    good = [a for a, *b in m if b and a.distance < 0.75 * b[0].distance]
    if len(good) < MIN_INLIERS:
        return {"inliers": 0, "good": len(good)}
    src = np.float32([kc[g.queryIdx].pt for g in good])
    dst = np.float32([kp[g.trainIdx].pt for g in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return {"inliers": 0, "good": len(good)}
    ninl = int(inl.sum())
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    h, w = crop.shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pc = corners @ M[:, :2].T + M[:, 2]
    # contrôle photométrique : région du parent ramenée dans le repère de la vue de détail
    Minv = cv2.invertAffineTransform(M)
    back = cv2.warpAffine(par, Minv, (w, h), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.ones_like(par, dtype=np.uint8), Minv, (w, h), flags=cv2.INTER_NEAREST) > 0
    ncc = None
    if valid.mean() > 0.5:
        a = crop[valid].astype(np.float32); b = back[valid].astype(np.float32)
        a -= a.mean(); b -= b.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        ncc = float((a * b).sum() / den) if den > 0 else None
    return {"inliers": ninl, "good": len(good), "scale": scale, "angle": angle, "corners": pc.tolist(),
            "inside": float(valid.mean()), "ncc": ncc}


def localize(seal: dict, parents: list[dict]) -> dict:
    t0 = time.time()
    rec = {"image_id": seal["image_id"], "act_id": seal["act_id"], "view": seal["view"], "version": VERSION,
           "seal_size": [seal["width"], seal["height"]], "candidates": []}
    crop, fc = read_gray(local_path(seal), CROP_MAX)
    kc, dc = features(crop)
    best = None
    for p in parents:
        if not local_path(p).exists():
            rec["candidates"].append({"parent": p["image_id"], "inliers": 0, "missing": True}); continue
        par, fp = read_gray(local_path(p), WORK_MAX)
        kp, dp = features(par)
        m = match(crop, kc, dc, par, kp, dp)
        if not m:
            rec["candidates"].append({"parent": p["image_id"], "inliers": 0}); continue
        cand = {"parent": p["image_id"], "parent_view": p["view"], "inliers": m["inliers"], "good": m["good"]}
        if m["inliers"] >= MIN_INLIERS:
            # coordonnées dans le repère du master du parent
            pts = np.array(m["corners"]) / fp
            x0, y0 = pts.min(0); x1, y1 = pts.max(0)
            W, H = p["width"], p["height"]
            cand.update({
                "box_master": [round(max(0, x0)), round(max(0, y0)), round(min(W, x1)), round(min(H, y1))],
                "quad_master": [[round(x, 1), round(y, 1)] for x, y in pts],
                "scale_master": m["scale"] / fp * fc,          # pixels master parent par pixel master détail
                "angle_deg": round(m["angle"], 2), "ncc": None if m["ncc"] is None else round(m["ncc"], 4),
                "inside": round(m["inside"], 3), "parent_size": [W, H]})
        rec["candidates"].append(cand)
        if cand["inliers"] >= MIN_INLIERS and (best is None or cand["inliers"] > best["inliers"]):
            best = cand
    if best is None:
        rec["status"] = "non_localisé"
    else:
        s = best["scale_master"]
        crop_like = best["ncc"] is not None and best["ncc"] >= NCC_CROP and best["inside"] > 0.95
        rec["status"] = "recadrage" if crop_like else "même_objet_autre_prise"
        rec["best"] = best
        rec["detail_gain"] = round(s, 3)   # > 1 : le parent montre le sceau en plus haute définition
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _one(item):
    s, ps = item
    if not ps:
        return {"image_id": s["image_id"], "act_id": s["act_id"], "view": s["view"], "version": VERSION,
                "status": "sans_parent", "candidates": []}
    try:
        return localize(s, ps)
    except Exception as e:  # image illisible : consigné, jamais deviné
        return {"image_id": s["image_id"], "act_id": s["act_id"], "view": s["view"],
                "version": VERSION, "status": "erreur", "error": repr(e)[:300]}


def run(acts: set[str] | None = None, out: Path = OUT, workers: int = 4) -> collections.Counter:
    import multiprocessing as mp
    pairs = [(s, ps) for s, ps in plan(load_manifest()) if not acts or s["act_id"] in acts]
    done = set()
    if out.exists() and not acts:
        done = {json.loads(l)["image_id"] for l in open(out)}
    todo = [x for x in pairs if x[0]["image_id"] not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    c = collections.Counter()
    with open(out, "a" if not acts else "w") as fh, mp.get_context("fork").Pool(workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(_one, todo)):
            c[rec["status"]] += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            if i % 25 == 0:
                print(i, len(todo), dict(c), flush=True)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "run"])
    ap.add_argument("--acts", default="")
    a = ap.parse_args(argv)
    acts = set(x for x in a.acts.split(",") if x) or None
    pairs = [(s, ps) for s, ps in plan(load_manifest()) if not acts or s["act_id"] in acts]
    if a.cmd == "fetch":
        print(dict(fetch(pairs)))
    else:
        print(dict(run(acts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
