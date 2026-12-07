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
