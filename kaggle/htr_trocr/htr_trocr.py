# FICHIER ENGENDRÉ par kaggle/htr_trocr/package.py — ne pas modifier à la main.
# Source : src/karolin/htr/catmus_eval.py + kaggle/htr_trocr/runner.py
"""Évaluation HTR sur CATMuS Medieval (latin, VIIe–XIVe s.) : taux d'erreur par caractère (CER).

Jeu : CATMuS/medieval (Hugging Face, CC BY 4.0), parties `dev` et `test`, latin, siècles ≤ 14.
Les fichiers parquet sont téléchargés dans `data/htr/catmus/` (hors dépôt) ; `SOURCE.json`
donne la révision exacte.

Discipline : `dev` sert à choisir (modèle par défaut, routage par écriture) ; `test` n'est lu
qu'une fois les choix figés et n'est jamais utilisé pour régler. Les lignes sont tirées de façon
déterministe, au plus `--cap` par cote (un manuscrit ou un fonds ne domine pas la moyenne).

Deux mesures :
- `cer` (graphématique, convention CATMuS) : NFC des deux côtés, espaces réduits. Les abréviations
  ne sont pas résolues dans la vérité terrain ; un modèle qui les développe est pénalisé.
- `cer_base` (lettres de base) : minuscules, diacritiques et signes suscrits retirés, ſ→s, j→i,
  v→u, æ→ae, œ→oe, lettres d'abréviation ramenées à leur lettre (ꝑ ꝓ → p, ꝗ ꝙ → q…), signes
  d'abréviation isolés et ponctuation retirés. Elle rend comparables des modèles formés à des
  conventions voisines ; elle ne remplace pas `cer`.

Moteurs :
- `kraken:<chemin .mlmodel>[@ink|@bbox|@frac:<f>]` (Kraken ≥ 6, à lancer avec l'interpréteur où Kraken
  est installé ; ligne de base estimée sur le profil d'encre par défaut) ;
- `trocr:<dépôt HF>` (transformers, VisionEncoderDecoder) ;
- `trocr-route:<json>` : un dépôt TrOCR par type d'écriture (métadonnée CATMuS), avec repli.

Usage :
    python -m karolin.htr.catmus_eval --engine kraken:data/htr/models/catmus-medieval-1.6.0.mlmodel \
        --split dev --cap 40
    python -m karolin.htr.catmus_eval --summarize      # agrège les sorties dans evaluation/results/
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path.cwd()
DATA = ROOT / "data" / "htr" / "catmus"
PREDS = ROOT / "data" / "htr" / "preds"
RESULTS = ROOT / "evaluation" / "results" / "htr_catmus.json"
MAX_CENTURY = 14
SEED = "karolin-htr-2026-12-07"

# Lettres d'abréviation et signes propres à la transcription graphématique (MUFI / Unicode).
BASE_MAP = {
    "ſ": "s", "ꝑ": "p", "ꝓ": "p", "ꝕ": "p", "ꝗ": "q", "ꝙ": "q", "ꝟ": "u",
    "ꝝ": "r", "ꝛ": "r", "ꝭ": "s", "ꝯ": "", "ꝰ": "", "⁊": "", "ꝫ": "", "ꝸ": "", "ꝩ": "u",
    "ꝥ": "th", "ꝧ": "th", "đ": "d", "ħ": "h", "ł": "l", "ƀ": "b", "ꝁ": "k", "ꝃ": "k",
    "ꜷ": "au", "ꜳ": "aa", "æ": "ae", "œ": "oe", "ꝏ": "oo", "ȝ": "g", "ꝺ": "d", "ꝼ": "f",
    "ꞃ": "r", "ꞅ": "s", "ꞇ": "t", "ı": "i", "ȷ": "j", "ɩ": "i", "ʒ": "z", "ꝣ": "z",
    "j": "i", "v": "u",
}
_WS = re.compile(r"\s+")


def norm_graphematic(s: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFC", s or "")).strip()


def norm_base(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    s = "".join(BASE_MAP.get(ch, ch) for ch in s)
    s = unicodedata.normalize("NFD", s)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat.startswith("M"):          # diacritiques, signes suscrits combinants
            continue
        if cat == "Co":                  # zone privée (MUFI) : signes d'abréviation
            continue
        if ch.isalpha() or ch.isdigit():
            out.append(ch)
        elif ch.isspace():
            out.append(" ")
        # ponctuation, symboles : retirés
    return _WS.sub(" ", "".join(out)).strip()


def edit_distance(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:  # pragma: no cover - repli pur Python
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def parse_name(path: str) -> dict:
    parts = Path(path).name.split(".")
    return {"language": parts[0][2:], "century": int(parts[1][2:]), "script_code": parts[2][2:]}


def sample(split: str, cap: int) -> list[dict]:
    """Lignes tirées de façon déterministe, au plus `cap` par cote."""
    import pyarrow.parquet as pq

    by_shelf: dict[str, list[dict]] = defaultdict(list)
    files = sorted(glob.glob(str(DATA / split / "*.parquet")))
    if not files:
        raise SystemExit(f"aucun parquet dans {DATA / split} : télécharger CATMuS d'abord")
    for f in files:
        meta = parse_name(f)
        if meta["language"] != "Lat" or meta["century"] > MAX_CENTURY:
            continue
        t = pq.read_table(f)
        for i, r in enumerate(t.to_pylist()):
            if not (r.get("text") or "").strip():
                continue
            key = hashlib.sha256(f"{SEED}|{Path(f).name}|{i}".encode()).hexdigest()
            by_shelf[r["shelfmark"]].append({
                "uid": f"{Path(f).stem}#{i}", "key": key, "text": r["text"],
                "image": r["im"]["bytes"], "century": r["century"], "script": r["script_type"],
                "genre": r["genre"], "project": r["project"], "shelfmark": r["shelfmark"],
                "documentary": r["genre"] == "Documents of practice",
            })
    rows = []
    for shelf in sorted(by_shelf):
        rows.extend(sorted(by_shelf[shelf], key=lambda r: r["key"])[:cap])
    return rows


# --------------------------------------------------------------------------- moteurs
def ink_baseline(im) -> int:
    """Ligne de base estimée sur une image de ligne : dernière rangée de la bande du corps
    d'écriture (profil horizontal d'encre ≥ moitié du maximum)."""
    import numpy as np
    a = np.asarray(im, dtype="float32")
    thr = a.mean() - 0.5 * a.std()
    prof = (a < thr).sum(axis=1).astype("float32")
    if prof.max() <= 0:
        return int(a.shape[0] * 0.7)
    rows = np.where(prof >= 0.5 * prof.max())[0]
    return int(min(a.shape[0] - 1, rows.max() + 1))


class KrakenEngine:
    """Kraken sur une image de ligne déjà découpée. `mode` : `bbox` (boîte entière),
    `ink` (ligne de base estimée sur le profil d'encre) ou `frac:<f>` (ligne de base à f × hauteur)."""

    def __init__(self, model_path: str, mode: str = "ink"):
        from kraken.lib import models
        self.path = model_path
        self.mode = mode
        self.net = models.load_any(model_path, device="cpu")

    def read(self, image_bytes: bytes) -> str:
        from PIL import Image
        from kraken import rpred
        from kraken.containers import BaselineLine, BBoxLine, Segmentation
        im = Image.open(io.BytesIO(image_bytes)).convert("L")
        w, h = im.size
        if self.mode == "bbox":
            seg = Segmentation(type="bbox", imagename="line", text_direction="horizontal-lr",
                               script_detection=False, lines=[BBoxLine(id="l0", bbox=(0, 0, w, h))])
        else:
            y = ink_baseline(im) if self.mode == "ink" else int(h * float(self.mode.split(":")[1]))
            y = max(1, min(h - 2, y))
            line = BaselineLine(id="l0", baseline=[(0, y), (w - 1, y)],
                                boundary=[(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
            seg = Segmentation(type="baselines", imagename="line", text_direction="horizontal-lr",
                               script_detection=False, lines=[line])
        recs = list(rpred.rpred(self.net, im, seg))
        return recs[0].prediction if recs else ""


class TrOCREngine:
    def __init__(self, repo: str, max_new_tokens: int = 160, num_beams: int = 1):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.repo = repo
        self.proc = TrOCRProcessor.from_pretrained(repo)
        self.model = VisionEncoderDecoderModel.from_pretrained(repo).eval()
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

    def read_batch(self, images: list[bytes]) -> list[str]:
        import torch
        from PIL import Image
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        pv = self.proc(images=ims, return_tensors="pt").pixel_values
        with torch.inference_mode():
            ids = self.model.generate(pv, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
                                      use_cache=True)   # certains dépôts désactivent le cache : ×3 en temps
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False)]


def engine_slug(spec: str) -> str:
    kind, _, target = spec.partition(":")
    if kind == "kraken":
        path, _, mode = target.partition("@")
        target = f"{Path(path).name}@{mode or 'ink'}"
    return f"{kind}__{re.sub(r'[^A-Za-z0-9.@-]+', '_', target)}"


def run(spec: str, split: str, cap: int, batch: int = 8, limit: int | None = None) -> Path:
    rows = sample(split, cap)
    if limit:
        rows = rows[:limit]
    kind, _, target = spec.partition(":")
    PREDS.mkdir(parents=True, exist_ok=True)
    out = PREDS / f"{engine_slug(spec)}__{split}__cap{cap}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["uid"] for l in out.open()}
    todo = [r for r in rows if r["uid"] not in done]
    print(f"{spec} {split}: {len(rows)} lignes, {len(todo)} à lire", flush=True)
    t0 = time.time()
    with out.open("a") as fh:
        if kind == "kraken":
            path, _, mode = target.partition("@")
            eng = KrakenEngine(path, mode or "ink")
            for k, r in enumerate(todo, 1):
                ts = time.time()
                pred = eng.read(r["image"])
                _write(fh, r, pred, time.time() - ts)
                if k % 50 == 0:
                    print(f"  {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        elif kind in ("trocr", "trocr-route"):
            if kind == "trocr":
                routes, default = {}, target
            else:
                cfg = json.loads(Path(target).read_text())
                routes, default = cfg["routes"], cfg["default"]
            engines: dict[str, TrOCREngine] = {}
            groups: dict[str, list[dict]] = defaultdict(list)
            for r in todo:
                groups[routes.get(r["script"], default)].append(r)
            n = 0
            for repo, items in groups.items():
                engines.setdefault(repo, TrOCREngine(repo))
                for i in range(0, len(items), batch):
                    chunk = items[i:i + batch]
                    ts = time.time()
                    preds = engines[repo].read_batch([r["image"] for r in chunk])
                    dt = (time.time() - ts) / len(chunk)
                    for r, p in zip(chunk, preds):
                        _write(fh, r, p, dt, model=repo)
                    n += len(chunk)
                    if n % 48 < batch:
                        print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        else:
            raise SystemExit(f"moteur inconnu : {spec}")
    print(f"écrit {out} en {time.time() - t0:.0f}s", flush=True)
    return out


def _write(fh, r: dict, pred: str, dt: float, model: str | None = None) -> None:
    gt = r["text"]
    rec = {k: r[k] for k in ("uid", "century", "script", "genre", "project", "shelfmark", "documentary")}
    rec.update({"gt": gt, "pred": pred, "seconds": round(dt, 3)})
    if model:
        rec["model"] = model
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.flush()


# --------------------------------------------------------------------------- agrégation
def score_lines(lines: list[dict]) -> dict:
    agg = {"lines": len(lines), "chars": 0, "errors": 0, "chars_base": 0, "errors_base": 0,
           "seconds_per_line": 0.0}
    for r in lines:
        g, p = norm_graphematic(r["gt"]), norm_graphematic(r["pred"])
        gb, pb = norm_base(r["gt"]), norm_base(r["pred"])
        agg["chars"] += len(g)
        agg["errors"] += edit_distance(p, g)
        agg["chars_base"] += len(gb)
        agg["errors_base"] += edit_distance(pb, gb)
        agg["seconds_per_line"] += r.get("seconds", 0.0)
    if lines:
        agg["seconds_per_line"] = round(agg["seconds_per_line"] / len(lines), 3)
    agg["cer"] = round(agg["errors"] / agg["chars"], 4) if agg["chars"] else None
    agg["cer_base"] = round(agg["errors_base"] / agg["chars_base"], 4) if agg["chars_base"] else None
    return agg


def summarize_file(path: Path) -> dict:
    lines = [json.loads(l) for l in path.open()]
    out = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "all": score_lines(lines)}
    for key, fn in (("by_genre", lambda r: "documentaire" if r["documentary"] else "livresque"),
                    ("by_century", lambda r: str(r["century"])),
                    ("by_script", lambda r: r["script"]),
                    ("by_shelfmark", lambda r: r["shelfmark"])):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in lines:
            groups[fn(r)].append(r)
        out[key] = {k: score_lines(v) for k, v in sorted(groups.items())}
    # moyenne macro par cote (chaque témoin pèse autant)
    shelf = [v["cer"] for v in out["by_shelfmark"].values() if v["cer"] is not None]
    out["all"]["cer_macro_shelfmark"] = round(sum(shelf) / len(shelf), 4) if shelf else None
    return out


def summarize() -> dict:
    source = json.loads((DATA / "SOURCE.json").read_text()) if (DATA / "SOURCE.json").exists() else {}
    res = {"dataset": {"repo": source.get("repo"), "revision": source.get("revision"),
                       "license": source.get("license"), "filter": f"latin, siècle ≤ {MAX_CENTURY}"},
           "metrics": {"cer": "NFC, espaces réduits (convention CATMuS, abréviations non résolues)",
                       "cer_base": "lettres de base (voir karolin.htr.catmus_eval.norm_base)"},
           "runs": {}}
    for p in sorted(PREDS.glob("*.jsonl")):
        res["runs"][p.stem] = summarize_file(p)
    prev = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for k in ("models", "decision", "readings", "contamination"):
        if k in prev:
            res[k] = prev[k]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args(argv)
    if a.engine:
        run(a.engine, a.split, a.cap, a.batch, a.limit)
    if a.summarize:
        res = summarize()
        for name, r in res["runs"].items():
            al = r["all"]
            doc = r["by_genre"].get("documentaire", {})
            print(f"{name}: CER {al['cer']} (base {al['cer_base']}, macro {al['cer_macro_shelfmark']}) "
                  f"documentaire {doc.get('cer')} n={al['lines']} {al['seconds_per_line']} s/ligne")



CATMUS_REVISION = 'e11965909ba89dea89476f665fc4d8541b0bf7a1'
CATMUS_FILES = [
 "dev/L-Lat.C-12.S-Car.Paris__BnF__lat__12270.H-befca.Part-0.parquet",
 "dev/L-Lat.C-12.S-Car.Paris__BnF__lat__12449.H-ec8fe.Part-0.parquet",
 "dev/L-Lat.C-12.S-Got_Doc_Scr.London__British_Library__Egerton_ms__3031.H-c4580.Part-0.parquet",
 "dev/L-Lat.C-12.S-Pra.Archives_departementales_des_Yvelines__45H8_17.H-e6801.Part-0.parquet",
 "dev/L-Lat.C-12.S-Pra.London__British_Library__Egerton_821.H-719f8.Part-0.parquet",
 "dev/L-Lat.C-13.S-Got_Doc_Scr.Nice__AM__AA_1_04.H-e8dd1.Part-0.parquet",
 "dev/L-Lat.C-13.S-Sem.Paris__BnF__lat__16085.H-fee1a.Part-0.parquet",
 "dev/L-Lat.C-14.S-Cur.Cambridge__University_Library__MS_Ff_1_28.H-31684.Part-0.parquet",
 "dev/L-Lat.C-14.S-Cur.Paris__Archives_nationales__LL_108A.H-e0dc4.Part-0.parquet",
 "dev/L-Lat.C-9.S-Car.Munich__Bayerische_Staatsbibliothek__Clm_29302.H-664f5.Part-0.parquet",
 "test/L-Lat.C-10.S-Car.Paris__BnF__lat__7499.H-77d2b.Part-0.parquet",
 "test/L-Lat.C-10.S-Car.Paris__BnF__lat__7499.H-77d2b.Part-1.parquet",
 "test/L-Lat.C-10.S-Car.Paris__BnF__lat__7499.H-77d2b.Part-2.parquet",
 "test/L-Lat.C-11.S-Car.Semur_en_Auxois__Bibliotheque_municipale__Ms__1.H-cb7d0.Part-0.parquet",
 "test/L-Lat.C-11.S-Sem.Angers__Archives_departementales_de_Maine_et_Loire___H_039__2_n__176_177.H-b9257.Part-0.parquet",
 "test/L-Lat.C-12.S-Car.Paris__BnF__lat__130.H-9ac57.Part-0.parquet",
 "test/L-Lat.C-12.S-Got_Doc_Scr.Liege__Archives_de_l_Etat__T51_13.H-f60ec.Part-0.parquet",
 "test/L-Lat.C-12.S-Pra.Montpellier__Bibliotheque_universitaire_Historique_de_Medecine__H318.H-8f0f7.Part-0.parquet",
 "test/L-Lat.C-13.S-Car.Paris__BnF__lat__8001.H-4017e.Part-0.parquet",
 "test/L-Lat.C-13.S-Got_Doc_Scr.Auxerre__Archives_departementales_de_l_Yonne___H_2404.H-73de4.Part-0.parquet",
 "test/L-Lat.C-13.S-Got_Doc_Scr.Paris__BnF__lat__10996.H-e4e63.Part-0.parquet",
 "test/L-Lat.C-13.S-Pra.Cambridge__Corpus_Christi_College__MS_29.H-c94e3.Part-0.parquet",
 "test/L-Lat.C-13.S-Pra.Paris__BnF__lat__17903.H-05922.Part-0.parquet",
 "test/L-Lat.C-14.S-Cur.Paris__Archives_nationales__LL_108B.H-ac4de.Part-0.parquet",
 "test/L-Lat.C-14.S-Cur.Paris__Bibliotheque_inter_universitaire_de_la_Sorbonne__193.H-e83ad.Part-0.parquet",
 "test/L-Lat.C-14.S-Sem.Paris__BnF__lat__14137.H-2ef79.Part-0.parquet",
 "test/L-Lat.C-14.S-Tex.Paris__BnF__NAL_730.H-ac465.Part-0.parquet",
 "test/L-Lat.C-9.S-Unc.Saint_Omer__BM_764.H-f211f.Part-0.parquet"
]

# ---------------------------------------------------------------------------- exécution Kaggle (CPU)
# Ajouté par kaggle/htr_trocr/package.py après le code de karolin.htr.catmus_eval.
# Noyau CPU : aucun quota d'accélérateur. Internet : téléchargement de CATMuS (révision figée) et
# des modèles TrOCR publics depuis Hugging Face (rien de privé, rien n'est envoyé).
import shutil as _shutil

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT / "data" / "htr" / "kaggle_run"
SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
ENGINES = [
    "trocr:medieval-data/trocr-medieval-base",
    "trocr-route:ROUTES",
    "trocr:LaMOP/TrOCR_Manicule_2026_Latin_Medieval",
    "trocr:LaMOP/TrOCR_Large_Manicule_2026_Latin_Medieval",
]
ROUTES = {"default": "medieval-data/trocr-medieval-base",
          "routes": {"Caroline": "medieval-data/trocr-medieval-latin-caroline",
                     "Praegothica": "medieval-data/trocr-medieval-praegothica",
                     "Textualis": "medieval-data/trocr-medieval-textualis",
                     "Cursiva": "medieval-data/trocr-medieval-cursiva",
                     "Semitextualis": "medieval-data/trocr-medieval-semitextualis"}}
CAPS = {"dev": 20, "test": 30}
BUDGET_S = 10.5 * 3600


def fetch_catmus() -> None:
    from huggingface_hub import hf_hub_download
    for f in CATMUS_FILES:
        dst = DATA / f
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download("CATMuS/medieval", f, repo_type="dataset", revision=CATMUS_REVISION)
        _shutil.copyfile(p, dst)
    (DATA / "SOURCE.json").write_text(json.dumps({"repo": "CATMuS/medieval", "revision": CATMUS_REVISION,
                                                  "license": "cc-by-4.0", "files": CATMUS_FILES}))


def kaggle_main() -> None:
    global DATA, PREDS
    t0 = time.time()
    if not SMOKE:
        DATA = WORK / "catmus"
        fetch_catmus()
    PREDS = WORK / "preds"
    (WORK / "routes.json").write_text(json.dumps(ROUTES))
    log = {"engines": [], "caps": CAPS, "catmus_revision": CATMUS_REVISION}
    for spec in (ENGINES[:1] if SMOKE else ENGINES):
        spec = spec.replace("ROUTES", str(WORK / "routes.json"))
        for split in ("dev", "test"):
            if time.time() - t0 > BUDGET_S:
                log["engines"].append({"spec": spec, "split": split, "status": "non lancé (budget)"})
                continue
            ts = time.time()
            out = run(spec, split, CAPS[split], batch=8, limit=2 if SMOKE else None)
            log["engines"].append({"spec": spec, "split": split, "file": out.name,
                                   "seconds": round(time.time() - ts, 1),
                                   "sha256": hashlib.sha256(out.read_bytes()).hexdigest()})
            (WORK / "htr_trocr_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    kaggle_main()
