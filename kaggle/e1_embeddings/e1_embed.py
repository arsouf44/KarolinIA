# KAROLIN UNIVERSALIS — Expérience E1 (Kaggle, GPU T4×2)
# Objet : (1) vérifier le matériel réellement alloué ; (2) acquérir le corpus d'images Karolin
# depuis l'URL publique R2 (lecture seule) avec contrôle MD5 ; (3) calculer des représentations
# multi-résolution avec plusieurs fondations visuelles gelées et mesurer leur coût réel ;
# (4) produire des descripteurs morphologiques classiques (HOG) comme baseline.
# Aucune étiquette n'est utilisée ici : l'évaluation se fait hors noyau (evaluation/).
# Les sorties (/kaggle/working) sont récupérées par `kaggle kernels output`.
import io, os, sys, json, time, math, hashlib, subprocess, platform, traceback, threading
import concurrent.futures as cf

T0 = time.time()
SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
OUT = os.environ.get("KAROLIN_OUT", "/kaggle/working")
CACHE = os.environ.get("KAROLIN_CACHE", "/tmp/karolin_cache")
MANIFEST_URL = os.environ.get("KAROLIN_MANIFEST_URL",
    "https://raw.githubusercontent.com/arsouf44/KarolinIA/claude/determined-dirac-l2gm82/data/manifests/images.jsonl")
MANIFEST_SHA256 = os.environ.get("KAROLIN_MANIFEST_SHA256", "920d353cf8ad24f14319b1bcec17f84cf8e9716b41bcdea9c29699712b5315b2")
R2 = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"
UA = {"User-Agent": "karolin-universalis/0.1 (research; read-only)"}
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
LOG = open(os.path.join(OUT, "e1_log.jsonl"), "a")


def log(event, **kw):
    rec = {"t": round(time.time() - T0, 2), "event": event, **kw}
    LOG.write(json.dumps(rec, ensure_ascii=False) + "\n"); LOG.flush()
    print(json.dumps(rec, ensure_ascii=False)[:600], flush=True)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

# ---------------------------------------------------------------- 0. matériel
if not SMOKE:
    sh("pip install -q -U 'timm>=1.0.20' 2>&1 | tail -1")
    try:
        from transformers import Siglip2VisionModel  # noqa: F401
    except Exception:
        sh("pip install -q -U 'transformers>=4.50' 2>&1 | tail -1")
import numpy as np
import torch
import timm
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

hw = {
    "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
    "mem": sh("free -g | head -2"), "disk": sh("df -h /tmp /kaggle/working 2>/dev/null"),
    "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
    "torch": torch.__version__, "cuda": torch.version.cuda, "timm": timm.__version__,
    "cuda_available": torch.cuda.is_available(), "n_gpu": torch.cuda.device_count(),
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
}
try:
    import transformers; hw["transformers"] = transformers.__version__
except Exception:
    pass
json.dump(hw, open(os.path.join(OUT, "hardware.json"), "w"), indent=1)
log("hardware", **{k: hw[k] for k in ("n_gpu", "gpus", "torch", "cuda", "timm", "cpu_count")})
if not SMOKE and hw["n_gpu"] < 1:
    log("abort", reason="aucun GPU alloué"); sys.exit(1)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32

# ---------------------------------------------------------------- 1. manifeste
import urllib.request
def fetch(url, tries=5):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)

mb = fetch(MANIFEST_URL)
msha = hashlib.sha256(mb).hexdigest()
log("manifest", sha256=msha, expected=MANIFEST_SHA256, ok=(msha == MANIFEST_SHA256))
if MANIFEST_SHA256 != "__MANIFEST_SHA256__" and msha != MANIFEST_SHA256:
    log("abort", reason="manifeste différent de la version attendue"); sys.exit(1)
rows = [json.loads(l) for l in mb.decode().splitlines() if l.strip()]
items = []
for r in rows:
    f = r["files"]
    src = f.get("jpg") or f.get("png")  # master de traitement : JPEG d'origine (PNG = décodage)
    if not src:
        continue
    items.append({"image_id": r["image_id"], "key": src["r2_key"], "md5": src["md5"],
                  "bytes": src["bytes"], "view": r["view"], "W": r["width"], "H": r["height"]})
if SMOKE:
    items = [it for it in items if it["bytes"] < 2_500_000][:24]
log("items", n=len(items), bytes=sum(i["bytes"] for i in items))

# ---------------------------------------------------------------- 2. acquisition + pyramide
G = 1024   # niveau global (côté long)
L1 = 2048  # niveau de tuilage (côté long)
gdir, tdir = os.path.join(CACHE, "g1024"), os.path.join(CACHE, "l2048")
os.makedirs(gdir, exist_ok=True); os.makedirs(tdir, exist_ok=True)


def safe(iid):
    return iid.replace("/", "__")


def acquire(it):
    gp = os.path.join(gdir, safe(it["image_id"]) + ".jpg")
    tp = os.path.join(tdir, safe(it["image_id"]) + ".jpg")
    if os.path.exists(gp) and os.path.exists(tp):
        return {"image_id": it["image_id"], "status": "cached"}
    t = time.time()
    data = fetch(R2 + it["key"])
    md5 = hashlib.md5(data).hexdigest()
    md5_ok = (it["md5"] is None) or (md5 == it["md5"])
    im = Image.open(io.BytesIO(data)); im.load()
    mode = im.mode
    im = im.convert("RGB")
    W, H = im.size
    for side, path in ((L1, tp), (G, gp)):
        s = min(1.0, side / max(W, H))
        im2 = im if s == 1.0 else im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)
        im2.save(path, quality=95)
    return {"image_id": it["image_id"], "status": "ok", "md5": md5, "md5_ok": md5_ok,
            "W": W, "H": H, "mode": mode, "bytes": len(data), "sec": round(time.time() - t, 2)}

t_acq = time.time()
acq = []
with cf.ThreadPoolExecutor(max_workers=12) as ex:
    futs = {ex.submit(acquire, it): it for it in items}
    for k, fu in enumerate(cf.as_completed(futs)):
        it = futs[fu]
        try:
            acq.append(fu.result())
        except Exception as e:
            acq.append({"image_id": it["image_id"], "status": "error", "error": repr(e)[:300]})
        if k % 250 == 0:
            log("acquire_progress", done=k, of=len(items))
with open(os.path.join(OUT, "acquisition.jsonl"), "w") as f:
    for a in acq:
        f.write(json.dumps(a) + "\n")
ok_ids = {a["image_id"] for a in acq if a["status"] in ("ok", "cached")}
dims = {a["image_id"]: (a.get("W"), a.get("H")) for a in acq if a.get("W")}
log("acquired", ok=len(ok_ids), errors=sum(a["status"] == "error" for a in acq),
    md5_mismatch=sum(1 for a in acq if a.get("md5_ok") is False),
    gbytes=round(sum(a.get("bytes", 0) for a in acq) / 1e9, 2), sec=round(time.time() - t_acq, 1))
items = [it for it in items if it["image_id"] in ok_ids]
for it in items:  # dimensions réelles du master (repère des coordonnées)
    if it["image_id"] in dims:
        it["W"], it["H"] = dims[it["image_id"]]

# ---------------------------------------------------------------- 3. modèles
# Seaux de rapports d'aspect (h/w) pour garder les proportions sans tout traiter un par un.
RATIOS = [1/3, 1/2, 2/3, 3/4, 1.0, 4/3, 3/2, 2.0, 3.0]


def bucket_shape(w, h, area, patch):
    r = h / w
    rb = min(RATIOS, key=lambda x: abs(math.log(x / r)))
    hh = math.sqrt(area * rb); ww = area / hh
    return max(patch, round(hh / patch) * patch), max(patch, round(ww / patch) * patch), rb


MEAN_IN, STD_IN = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def to_tensor(im, H, W, mean, std):
    a = np.asarray(im.resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    a = (a - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1))


class _FF(torch.nn.Module):
    """Expose forward_features comme forward (pour DataParallel)."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m.forward_features(x)


def _mover(dev):
    def hook(mod, args, kwargs):
        args = tuple(a.to(dev) if torch.is_tensor(a) else a for a in args)
        kwargs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        return args, kwargs
    return hook


class TimmViT:
    def __init__(self, name, side, multi_gpu_split=False):
        self.name, self.side = name, side
        t = time.time()
        self.m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
        self.m.eval()
        cfg = self.m.pretrained_cfg
        self.mean, self.std = cfg.get("mean", MEAN_IN), cfg.get("std", STD_IN)
        self.patch = self.m.patch_embed.patch_size[0]
        self.n_params = sum(p.numel() for p in self.m.parameters())
        self.split = multi_gpu_split and torch.cuda.device_count() > 1
        self.runner = _FF(self.m)
        if DEV == "cuda":
            self.m.half()
            if self.split:
                # Parallélisme de modèle : première moitié des blocs sur cuda:0, seconde sur cuda:1.
                self.m.to("cuda:0")
                n = len(self.m.blocks)
                for i, b in enumerate(self.m.blocks):
                    if i >= n // 2:
                        b.to("cuda:1")
                    b.register_forward_pre_hook(_mover("cuda:0" if i < n // 2 else "cuda:1"), with_kwargs=True)
                self.m.norm.to("cuda:1")
                self.m.norm.register_forward_pre_hook(_mover("cuda:1"), with_kwargs=True)
            else:
                self.m.to("cuda:0")
                if torch.cuda.device_count() > 1:
                    self.runner = torch.nn.DataParallel(_FF(self.m))
        self.load_sec = round(time.time() - t, 1)

    @torch.no_grad()
    def features(self, x):
        """Renvoie (cls, moyenne des jetons de patch, jetons de patch)."""
        x = x.to("cuda:0" if DEV == "cuda" else "cpu", dtype=DT)
        tok = self.runner(x)
        npre = getattr(self.m, "num_prefix_tokens", 1)
        cls = tok[:, 0]
        patches = tok[:, npre:]
        if not torch.isfinite(cls).all():
            raise FloatingPointError("valeurs non finies en sortie (fp16)")
        return cls.float().cpu(), patches.mean(1).float().cpu(), patches


class SigLIP2:
    def __init__(self, name, side=384):
        from transformers import AutoModel, AutoProcessor
        t = time.time()
        self.name, self.side = name, side
        self.model = AutoModel.from_pretrained(name, torch_dtype=DT).eval().to("cuda:0" if DEV == "cuda" else "cpu")
        self.proc = AutoProcessor.from_pretrained(name)
        self.n_params = sum(p.numel() for p in self.model.vision_model.parameters())
        self.mean, self.std = self.proc.image_processor.image_mean, self.proc.image_processor.image_std
        self.patch = 14
        self.load_sec = round(time.time() - t, 1)

    @torch.no_grad()
    def features(self, x):
        x = x.to("cuda:0" if DEV == "cuda" else "cpu", dtype=DT)
        out = self.model.vision_model(pixel_values=x)
        pooled = out.pooler_output
        tok = out.last_hidden_state
        return pooled.float().cpu(), tok.mean(1).float().cpu(), tok


def load_img(path):
    return Image.open(path).convert("RGB")


def run_global(model, key, area, ids, fixed=None, bs=16):
    """Plongements globaux : image entière, proportions conservées (seaux d'aspect)."""
    groups = {}
    for it in ids:
        W, H = it["W"], it["H"]
        if fixed:
            shape = (fixed, fixed, 1.0)
        else:
            shape = bucket_shape(W, H, area, model.patch)
        groups.setdefault(shape[:2], []).append(it)
    cls_d, avg_d = {}, {}
    t = time.time(); n = 0
    for (hh, ww), lst in groups.items():
        for i in range(0, len(lst), bs):
            chunk = lst[i:i + bs]
            ims = []
            for it in chunk:
                im = load_img(os.path.join(gdir, safe(it["image_id"]) + ".jpg"))
                if fixed:  # remplissage blanc pour conserver les proportions
                    w0, h0 = im.size; s = fixed / max(w0, h0)
                    im = im.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.BICUBIC)
                    canvas = Image.new("RGB", (fixed, fixed), (255, 255, 255))
                    canvas.paste(im, ((fixed - im.size[0]) // 2, (fixed - im.size[1]) // 2)); im = canvas
                ims.append(to_tensor(im, hh, ww, model.mean, model.std))
            x = torch.stack(ims)
            c, a, _ = model.features(x)
            for it, cc, aa in zip(chunk, c, a):
                cls_d[it["image_id"]] = cc.numpy(); avg_d[it["image_id"]] = aa.numpy()
            n += len(chunk)
    sec = time.time() - t
    order = [it["image_id"] for it in ids if it["image_id"] in cls_d]
    np.save(os.path.join(OUT, f"emb_{key}_global_cls.npy"), np.stack([cls_d[i] for i in order]).astype(np.float16))
    np.save(os.path.join(OUT, f"emb_{key}_global_avg.npy"), np.stack([avg_d[i] for i in order]).astype(np.float16))
    json.dump(order, open(os.path.join(OUT, f"emb_{key}_global_ids.json"), "w"))
    return {"n": n, "sec": round(sec, 1), "img_per_sec": round(n / max(sec, 1e-6), 2), "n_shapes": len(groups)}


def run_tiles(model, key, ids, tile=512, stride=384, bs=24):
    """Tuilage du niveau 2048 : plongement de chaque tuile + coordonnées dans le repère du master."""
    recs, cls_l, avg_l = [], [], []
    t = time.time()
    batch, meta = [], []

    def flush():
        if not batch:
            return
        x = torch.stack(batch)
        c, a, _ = model.features(x)
        cls_l.append(c.numpy().astype(np.float16)); avg_l.append(a.numpy().astype(np.float16))
        recs.extend(meta); batch.clear(); meta.clear()

    for it in ids:
        im = load_img(os.path.join(tdir, safe(it["image_id"]) + ".jpg"))
        w, h = im.size
        sx, sy = it["W"] / w, it["H"] / h  # facteur vers le master
        xs = list(range(0, max(1, w - tile) + 1, stride)) or [0]
        ys = list(range(0, max(1, h - tile) + 1, stride)) or [0]
        if xs[-1] + tile < w: xs.append(max(0, w - tile))
        if ys[-1] + tile < h: ys.append(max(0, h - tile))
        for y in ys:
            for x in xs:
                crop = im.crop((x, y, min(w, x + tile), min(h, y + tile)))
                if crop.size != (tile, tile):
                    canvas = Image.new("RGB", (tile, tile), (255, 255, 255)); canvas.paste(crop, (0, 0)); crop = canvas
                batch.append(to_tensor(crop, tile, tile, model.mean, model.std))
                meta.append({"image_id": it["image_id"],
                             "box_master": [round(x * sx), round(y * sy), round(min(w, x + tile) * sx), round(min(h, y + tile) * sy)]})
                if len(batch) >= bs:
                    flush()
    flush()
    sec = time.time() - t
    np.save(os.path.join(OUT, f"emb_{key}_tiles_cls.npy"), np.concatenate(cls_l))
    np.save(os.path.join(OUT, f"emb_{key}_tiles_avg.npy"), np.concatenate(avg_l))
    with open(os.path.join(OUT, f"emb_{key}_tiles_meta.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return {"n_tiles": len(recs), "sec": round(sec, 1), "tiles_per_sec": round(len(recs) / max(sec, 1e-6), 2)}


SEAL_VIEWS = {"sceau", "sceau-revers", "monogramme", "souscription", "signature"}
DOC_VIEWS = {"recto", "verso", "vue", "facsimile", "musee"}
seal_items = [it for it in items if it["view"] in SEAL_VIEWS]
doc_items = [it for it in items if it["view"] in DOC_VIEWS]

if SMOKE:
    PLAN = [("dinov2s", "timm", "vit_small_patch14_dinov2.lvd142m", {"area": 224 * 224}, items, False),
            ("dinov3s", "timm", "vit_small_patch16_dinov3.lvd1689m", {"area": 224 * 224}, items, False),
            ("siglip2b", "siglip", "google/siglip2-base-patch16-224", {"fixed": 224}, items, False)]
else:
    PLAN = [
        ("dinov2L", "timm", "vit_large_patch14_dinov2.lvd142m", {"area": 518 * 518}, items, False),
        ("dinov3L", "timm", "vit_large_patch16_dinov3.lvd1689m", {"area": 512 * 512}, items, True),
        ("siglip2", "siglip", "google/siglip2-so400m-patch14-384", {"fixed": 384}, items, False),
        ("dinov3Hp", "timm", "vit_huge_plus_patch16_dinov3.lvd1689m", {"area": 512 * 512}, items, False),
        ("dinov3_7b", "timm7b", "vit_7b_patch16_dinov3.lvd1689m", {"area": 256 * 256}, seal_items, False),
    ]
results = {}
for key, kind, name, opts, subset, do_tiles in PLAN:
    try:
        if DEV == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if kind == "siglip":
            model = SigLIP2(name)
        else:
            model = TimmViT(name, None, multi_gpu_split=(kind == "timm7b"))
        log("model_loaded", key=key, name=name, params=model.n_params, load_sec=model.load_sec)
        bs = 2 if kind == "timm7b" else (8 if key == "dinov3Hp" else 16)
        g = run_global(model, key, opts.get("area"), subset, fixed=opts.get("fixed"), bs=bs)
        res = {"name": name, "params": model.n_params, "load_sec": model.load_sec, "global": g,
               "subset": "seal_views" if subset is seal_items else "all"}
        if do_tiles:
            res["tiles"] = run_tiles(model, key, doc_items if not SMOKE else items)
        if DEV == "cuda":
            res["peak_mem_gb"] = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]
        results[key] = res
        log("model_done", key=key, **{k: v for k, v in res.items() if k != "name"})
        del model
    except Exception as e:
        results[key] = {"name": name, "error": repr(e)[:500], "trace": traceback.format_exc()[-1500:]}
        log("model_error", key=key, error=repr(e)[:300])
    json.dump(results, open(os.path.join(OUT, "e1_results.json"), "w"), indent=1)

# ---------------------------------------------------------------- 4. baseline morphologique classique
try:
    from skimage.feature import hog
    t = time.time(); feats = []; ids = []
    for it in items:
        im = load_img(os.path.join(gdir, safe(it["image_id"]) + ".jpg")).convert("L")
        w0, h0 = im.size; s = 256 / max(w0, h0)
        im = im.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.BICUBIC)
        canvas = Image.new("L", (256, 256), 255); canvas.paste(im, ((256 - im.size[0]) // 2, (256 - im.size[1]) // 2))
        feats.append(hog(np.asarray(canvas), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)).astype(np.float16))
        ids.append(it["image_id"])
    np.save(os.path.join(OUT, "emb_hog_global.npy"), np.stack(feats))
    json.dump(ids, open(os.path.join(OUT, "emb_hog_global_ids.json"), "w"))
    results["hog"] = {"n": len(ids), "sec": round(time.time() - t, 1), "dim": int(feats[0].shape[0])}
    log("hog_done", **results["hog"])
except Exception as e:
    results["hog"] = {"error": repr(e)[:300]}
json.dump(results, open(os.path.join(OUT, "e1_results.json"), "w"), indent=1)
log("end", total_sec=round(time.time() - T0, 1))
