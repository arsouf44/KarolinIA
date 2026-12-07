"""Lecture HTR qualifiée d'une image (ligne déjà découpée ou page entière).

Moteur : Kraken + modèle CATMuS Medieval 1.6.0 (Zenodo 10.5281/zenodo.21488839, CC BY 4.0),
segmentation de page par le modèle `blla` livré avec Kraken. Le résultat est une **lecture
automatique graphématique** (abréviations non résolues, ponctuation et lettres telles que tracées) :
jamais un texte édité, jamais une source pour un fait historique sans contrôle humain. Chaque
lecture porte le taux d'erreur mesuré sur le test CATMuS tenu à l'écart
(`evaluation/results/htr_catmus.json`) et la confiance de Kraken par ligne.

Kraken vit dans un environnement à part (ses dépendances PyTorch diffèrent) : si `kraken` n'est pas
importable, `read_image` passe par l'interpréteur désigné par `KAROLIN_HTR_PYTHON`. Sans l'un ni
l'autre, la fonction répond `available: false` : la capacité n'est jamais simulée.

Usage : python -m karolin.htr.read <image> [--line]   (sortie JSON)
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = Path(os.environ.get("KAROLIN_HTR_MODEL", ROOT / "data" / "htr" / "models" / "catmus-medieval-1.6.0.mlmodel"))
MODEL_SHA256 = "227d10f15a936c2492105b7796a6152647c742f248af117856f417008eadbc9c"
RESULTS = ROOT / "evaluation" / "results" / "htr_catmus.json"
QUALIFICATION = ("lecture automatique (HTR) graphématique, non éditée : abréviations non résolues ; "
                 "à vérifier sur l'image avant tout usage comme témoignage")


def measured_error() -> dict | None:
    """CER mesuré sur le test CATMuS (latin ≤ XIVe s.) pour le moteur retenu, s'il existe."""
    if not RESULTS.exists():
        return None
    res = json.loads(RESULTS.read_text())
    dec = res.get("decision") or {}
    run = res.get("runs", {}).get(dec.get("test_run", ""))
    if not run:
        return None
    return {"run": dec["test_run"], "cer": run["all"]["cer"], "cer_base": run["all"]["cer_base"],
            "cer_documentaire": run["by_genre"].get("documentaire", {}).get("cer"),
            "lignes": run["all"]["lines"], "jeu": "CATMuS/medieval test, latin, siècles ≤ 14"}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _read_local(image: Path, line: bool) -> dict:
    from PIL import Image
    from kraken import blla, rpred
    from kraken.containers import BaselineLine, Segmentation
    from kraken.lib import models

    from karolin.htr.catmus_eval import ink_baseline
    if not MODEL.exists():
        return {"available": False, "reason": f"modèle absent : {MODEL}"}
    if _sha256(MODEL) != MODEL_SHA256:
        return {"available": False, "reason": "empreinte SHA-256 du modèle différente de celle évaluée"}
    net = models.load_any(str(MODEL), device="cpu")
    im = Image.open(image)
    im.load()
    if line:
        g = im.convert("L")
        w, h = g.size
        y = max(1, min(h - 2, ink_baseline(g)))
        seg = Segmentation(type="baselines", imagename=str(image), text_direction="horizontal-lr",
                           script_detection=False,
                           lines=[BaselineLine(id="l0", baseline=[(0, y), (w - 1, y)],
                                               boundary=[(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])])
        im = g
    else:
        seg = blla.segment(im, device="cpu")
    lines = []
    for rec in rpred.rpred(net, im, seg):
        conf = [float(c) for c in (rec.confidences or [])]
        lines.append({"text": rec.prediction,
                      "confidence": round(sum(conf) / len(conf), 4) if conf else None,
                      "baseline": [list(map(int, p)) for p in (getattr(rec, "baseline", None) or [])]})
    import kraken
    return {"available": True, "engine": f"kraken {getattr(kraken, '__version__', '')}".strip(),
            "model": MODEL.name, "model_sha256": MODEL_SHA256, "mode": "ligne" if line else "page (segmentation blla)",
            "image": str(image), "lines": lines, "qualification": QUALIFICATION,
            "measured_error": measured_error()}


def read_image(image: str | Path, line: bool = False) -> dict:
    image = Path(image)
    if not image.exists():
        return {"available": False, "reason": f"image introuvable : {image}"}
    try:
        import kraken  # noqa: F401
    except ImportError:
        py = os.environ.get("KAROLIN_HTR_PYTHON")
        if not py:
            return {"available": False,
                    "reason": "Kraken absent de cet environnement et KAROLIN_HTR_PYTHON non défini "
                              "(interpréteur où Kraken est installé)"}
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        r = subprocess.run([py, "-W", "ignore", "-m", "karolin.htr.read", str(image)] + (["--line"] if line else []),
                           capture_output=True, text=True, timeout=1800, env=env)
        if r.returncode != 0:
            return {"available": False, "reason": f"échec de l'interpréteur HTR : {r.stderr[-300:]}"}
        return json.loads(r.stdout)
    return _read_local(image, line)


def main(argv=None) -> None:
    args = list(argv if argv is not None else sys.argv[1:])
    line = "--line" in args
    args = [a for a in args if a != "--line"]
    if len(args) != 1:
        raise SystemExit("usage : python -m karolin.htr.read <image> [--line]")
    print(json.dumps(read_image(args[0], line), ensure_ascii=False))


if __name__ == "__main__":
    main()
