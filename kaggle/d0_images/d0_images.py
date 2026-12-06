# KAROLIN UNIVERSALIS — D0 : préparation du jeu d'images (Kaggle, CPU UNIQUEMENT — aucun quota GPU/TPU)
#
# Règle du commanditaire : aucun lancement GPU/TPU tant que le modèle ET les données ne sont pas
# prêts. Ce noyau CPU prépare les données une fois pour toutes ; les noyaux GPU/TPU montent sa
# sortie (`kernel_sources`) et ne téléchargent rien.
#
# Étapes : manifeste épinglé (sha256) → acquisition des masters depuis l'URL publique R2 (lecture
# seule, contrôle MD5 = ETag) → pyramide JPEG q95 (côté long 1024 et 2048) → archives tar non
# compressées (les JPEG le sont déjà) → index + READY.json (sha256 de chaque archive).
# Une photographie partagée par plusieurs actes n'est traitée qu'une fois (clé = objet R2 master).
# v2 (2026-12-06) : orientation EXIF appliquée (163 photos pivotées) ; MD5 absent du manifeste →
# contrôle par la taille (240 objets) ; READY exige aussi tailles et dimensions concordantes.
import io, os, sys, json, time, hashlib, tarfile, platform, subprocess
import concurrent.futures as cf
import urllib.request

T0 = time.time()
SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
OUT = os.environ.get("KAROLIN_OUT", "/kaggle/working")
TMP = os.environ.get("KAROLIN_TMP", "/tmp/karolin_d0")
MANIFEST_URL = os.environ.get("KAROLIN_MANIFEST_URL",
    "https://raw.githubusercontent.com/arsouf44/KarolinIA/claude/determined-dirac-l2gm82/data/manifests/images.jsonl")
MANIFEST_SHA256 = os.environ.get("KAROLIN_MANIFEST_SHA256",
    "bf2f3419052fe981e46906f8e960c145c576035a899ea475ca0a87c5d5136aed")
R2 = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"
UA = {"User-Agent": "karolin-universalis/0.1 (research; read-only)"}
LEVELS = {"g1024": 1024, "l2048": 2048}
N_SHARDS = 16
os.makedirs(OUT, exist_ok=True)
for lv in LEVELS:
    os.makedirs(os.path.join(TMP, lv), exist_ok=True)
LOG = open(os.path.join(OUT, "d0_log.jsonl"), "a")


def log(event, **kw):
    rec = {"t": round(time.time() - T0, 2), "event": event, **kw}
    LOG.write(json.dumps(rec, ensure_ascii=False) + "\n"); LOG.flush()
    print(json.dumps(rec, ensure_ascii=False)[:600], flush=True)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def fetch(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


from PIL import Image, ImageOps  # noqa: E402
Image.MAX_IMAGE_PIXELS = None

hw = {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
      "mem": sh("free -g | head -2"), "disk": sh("df -h /tmp /kaggle/working 2>/dev/null"),
      "nvidia_smi": sh("nvidia-smi -L 2>/dev/null") or "aucun GPU (attendu)", "pillow": Image.__version__}
json.dump(hw, open(os.path.join(OUT, "d0_hardware.json"), "w"), indent=1)
log("hardware", cpu=hw["cpu_count"], gpu=hw["nvidia_smi"][:80])

# ---------------------------------------------------------------- manifeste épinglé
mb = fetch(MANIFEST_URL)
msha = hashlib.sha256(mb).hexdigest()
log("manifest", sha256=msha, expected=MANIFEST_SHA256, ok=(msha == MANIFEST_SHA256))
if msha != MANIFEST_SHA256:
    log("abort", reason="manifeste différent de la version épinglée"); sys.exit(1)
rows = [json.loads(l) for l in mb.decode().splitlines() if l.strip()]
photos = {}  # clé R2 master -> enregistrement
for r in rows:
    f = r.get("files") or {}
    src = f.get("jpg") or f.get("png")  # master de traitement : JPEG d'origine (PNG = décodage sans perte)
    if not src or r.get("acquisition_status") != "available_r2":
        continue
    p = photos.setdefault(src["r2_key"], {"key": src["r2_key"], "md5": src["md5"], "bytes": src["bytes"],
                                           "W": r["width"], "H": r["height"], "image_ids": []})
    p["image_ids"].append(r["image_id"])
items = sorted(photos.values(), key=lambda p: p["key"])
ONLY = [k for k in os.environ.get("KAROLIN_ONLY_KEYS", "").split(",") if k]
if ONLY:
    items = [it for it in items if it["key"] in ONLY]
elif SMOKE:
    items = [it for it in items if it["bytes"] < 2_500_000][:24]
log("items", photographs=len(items), appearances=sum(len(i["image_ids"]) for i in items),
    bytes=sum(i["bytes"] for i in items))


def stem(key):
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def acquire(it):
    s = stem(it["key"])
    paths = {lv: os.path.join(TMP, lv, s + ".jpg") for lv in LEVELS}
    t = time.time()
    data = fetch(R2 + it["key"])
    md5 = hashlib.md5(data).hexdigest()
    im = Image.open(io.BytesIO(data)); im.load()
    mode = im.mode
    raw_size = im.size
    orientation = im.getexif().get(0x0112, 1)
    im = ImageOps.exif_transpose(im)          # orientation d'affichage = celle du manifeste et des annotations
    im = im.convert("RGB")
    W, H = im.size
    # MD5 du manifeste absent (objets sans empreinte) : contrôle par la taille exacte, MD5 calculé consigné.
    md5_ref = it["md5"] if it["md5"] not in (None, "", "None") else None
    md5_ok = (md5 == md5_ref) if md5_ref else None
    out = {"key": it["key"], "stem": s, "image_ids": it["image_ids"], "status": "ok", "md5": md5,
           "md5_ok": md5_ok, "md5_reference": "manifeste" if md5_ref else "absente du manifeste : contrôle par la taille",
           "size_ok": len(data) == it["bytes"], "W": W, "H": H, "raw_size": list(raw_size),
           "exif_orientation": orientation, "dims_match_manifest": (W, H) == (it["W"], it["H"]),
           "mode": mode, "bytes": len(data), "levels": {}}
    for lv, side in LEVELS.items():
        sc = min(1.0, side / max(W, H))
        im2 = im if sc == 1.0 else im.resize((max(1, round(W * sc)), max(1, round(H * sc))), Image.LANCZOS)
        im2.save(paths[lv], quality=95)
        b = open(paths[lv], "rb").read()
        out["levels"][lv] = {"w": im2.size[0], "h": im2.size[1], "scale": sc, "sha256": hashlib.sha256(b).hexdigest(),
                             "bytes": len(b)}
    out["sec"] = round(time.time() - t, 2)
    return out


t_acq = time.time()
results = []
with cf.ThreadPoolExecutor(max_workers=min(16, 4 * (os.cpu_count() or 2))) as ex:
    futs = {ex.submit(acquire, it): it for it in items}
    for k, fu in enumerate(cf.as_completed(futs)):
        it = futs[fu]
        try:
            results.append(fu.result())
        except Exception as e:
            results.append({"key": it["key"], "image_ids": it["image_ids"], "status": "error", "error": repr(e)[:300]})
        if k % 250 == 0:
            log("progress", done=k, of=len(items), sec=round(time.time() - t_acq))
ok = [r for r in results if r["status"] == "ok"]
log("acquired", ok=len(ok), errors=len(results) - len(ok), md5_bad=sum(1 for r in ok if r["md5_ok"] is False),
    md5_absent=sum(1 for r in ok if r["md5_ok"] is None), size_bad=sum(1 for r in ok if not r["size_ok"]),
    exif_rotated=sum(1 for r in ok if r["exif_orientation"] not in (1, None)),
    dims_mismatch=sum(1 for r in ok if not r["dims_match_manifest"]), sec=round(time.time() - t_acq),
    mb=round(sum(r["bytes"] for r in ok) / 2**20))

# ---------------------------------------------------------------- archives + index
os.makedirs(os.path.join(OUT, "pyramid"), exist_ok=True)
ok.sort(key=lambda r: r["stem"])
shards = {}
for lv in LEVELS:
    for i in range(N_SHARDS):
        shards[(lv, i)] = tarfile.open(os.path.join(OUT, "pyramid", f"{lv}_{i:02d}.tar"), "w")
for r in ok:
    i = int(r["stem"], 16) % N_SHARDS
    for lv in LEVELS:
        shards[(lv, i)].add(os.path.join(TMP, lv, r["stem"] + ".jpg"), arcname=f"{lv}/{r['stem']}.jpg")
        r["levels"][lv]["shard"] = f"pyramid/{lv}_{i:02d}.tar"
for t in shards.values():
    t.close()
with open(os.path.join(OUT, "pyramid_index.jsonl"), "w") as f:
    for r in sorted(results, key=lambda r: r["key"]):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


archives = {}
for (lv, i) in sorted(shards):
    p = os.path.join(OUT, "pyramid", f"{lv}_{i:02d}.tar")
    archives[f"pyramid/{lv}_{i:02d}.tar"] = {"sha256": sha_file(p), "bytes": os.path.getsize(p)}
ready = {
    "dataset": "karolin-pyramid", "version": 1, "smoke": SMOKE,
    "manifest_sha256": msha, "photographs": len(ok), "appearances": sum(len(r["image_ids"]) for r in ok),
    "errors": [r for r in results if r["status"] != "ok"],
    "md5_mismatch": [r["key"] for r in ok if r["md5_ok"] is False],
    "size_mismatch": [r["key"] for r in ok if not r["size_ok"]],
    "md5_absent_verified_by_size": sum(1 for r in ok if r["md5_ok"] is None and r["size_ok"]),
    "dims_mismatch_after_exif": [r["key"] for r in ok if not r["dims_match_manifest"]],
    "exif_transposed": sum(1 for r in ok if r["exif_orientation"] not in (1, None)),
    "levels": LEVELS, "archives": archives, "index": "pyramid_index.jsonl",
    "index_sha256": sha_file(os.path.join(OUT, "pyramid_index.jsonl")),
    "seconds_total": round(time.time() - T0),
}
# Le jeu n'est déclaré prêt que s'il est complet et intègre.
ready["ready"] = ((not ready["errors"]) and (not ready["md5_mismatch"]) and (not ready["size_mismatch"])
                  and (not ready["dims_mismatch_after_exif"]) and len(ok) == len(items) and not ONLY)
json.dump(ready, open(os.path.join(OUT, "READY.json"), "w"), indent=1)
log("done", ready=ready["ready"], photographs=len(ok), total_gb=round(sum(a["bytes"] for a in archives.values()) / 2**30, 2))
