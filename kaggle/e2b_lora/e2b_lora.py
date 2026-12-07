"""KAROLIN E2b — LoRA des derniers blocs de DINOv3-H+ entraînée avec la tête KAROLIN-Adapter.

Question mesurée : adapter la fondation visuelle elle-même (et non plus seulement projeter ses
représentations gelées, E2a) améliore-t-il les tâches T1–T5, au même protocole ?

Protocole (cahier §20-22 ; `karolin.vision.protocol`, identique à E2a) :
  - éléments, groupes d'indépendance, plis, étiquettes, mémoires et métriques de E2a ;
  - pli HOLD (0) tenu à l'écart : rien de ses groupes n'est vu à l'entraînement ;
  - trois variantes évaluées sur les MÊMES requêtes du pli HOLD :
      gelé      : [n(cls) ; n(moyenne des patchs)] du modèle inchangé ;
      adaptateur: E2a (tête seule, 60 époques) sur ces représentations gelées ;
      LoRA      : LoRA (r=16) sur les TAIL derniers blocs + tête, entraînées conjointement ;
  - gains appariés (LoRA − adaptateur, LoRA − gelé) par requête, IC bootstrap par groupes.
Images : pyramide d0 (côté long 1024, EXIF corrigé, MD5 contrôlé), ramenées à 512² pixels en
conservant les proportions (seaux d'aspect, comme E1).
Calcul : les blocs gelés sont parcourus une seule fois (jetons mis en cache) ; seuls les TAIL derniers
blocs sont recalculés à chaque pas (point de contrôle par bloc, fp16 + GradScaler).

Entrées montées : sortie du noyau `arsenegomez/karolin-d0-images` (READY.json, pyramid/*.tar) ;
jeu privé `arsenegomez/karolin-e2b-inputs` (vision_items.jsonl, adapter.py, protocol.py, MANIFEST.json).
Internet : seulement les poids timm de DINOv3 (Hugging Face) et timm si l'image est trop ancienne.
KAROLIN_SMOKE=1 : test CPU (petit modèle, quelques images, 2 époques).
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

T0 = time.time()
SMOKE = os.environ.get("KAROLIN_SMOKE") == "1"
WORK = Path(os.environ.get("KAROLIN_WORK", "/kaggle/working"))
MODEL = os.environ.get("KAROLIN_MODEL", "vit_small_patch16_dinov3.lvd1689m" if SMOKE else "vit_huge_plus_patch16_dinov3.lvd1689m")
AREA = int(os.environ.get("KAROLIN_AREA", str(224 * 224 if SMOKE else 512 * 512)))
TAIL = int(os.environ.get("KAROLIN_TAIL", "2" if SMOKE else "8"))
LORA_R = int(os.environ.get("KAROLIN_LORA_R", "4" if SMOKE else "16"))
EPOCHS = int(os.environ.get("KAROLIN_EPOCHS", "2" if SMOKE else "12"))
BATCH = int(os.environ.get("KAROLIN_BATCH", "32" if SMOKE else "96"))
SUB = int(os.environ.get("KAROLIN_SUB", "16" if SMOKE else "24"))          # sous-lot par forme d'image
BUDGET_H = float(os.environ.get("KAROLIN_BUDGET_H", "0.15" if SMOKE else "1.2"))
MAX_ITEMS = int(os.environ.get("KAROLIN_MAX_ITEMS", "120" if SMOKE else "0"))
HOLD = 0
SEED = 1364
RATIOS = [1 / 3, 1 / 2, 2 / 3, 3 / 4, 1.0, 4 / 3, 3 / 2, 2.0, 3.0]
LOG = WORK / "e2b_log.jsonl"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def log(**kw):
    kw["t"] = round(time.time() - T0, 1)
    print(json.dumps(kw, ensure_ascii=False)[:900], flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def find_dir(marker: str, key: str, value: str, env: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    for m in glob.glob(f"/kaggle/input/**/{marker}", recursive=True):
        try:
            if json.loads(Path(m).read_text()).get(key) == value:
                return Path(m).parent
        except (OSError, json.JSONDecodeError):
            continue
    raise SystemExit(f"entrée introuvable : {marker} avec {key}={value}")


def load_module(name: str, path: Path, sha: str) -> types.ModuleType:
    src = path.read_bytes()
    if hashlib.sha256(src).hexdigest() != sha:
        raise SystemExit(f"{path.name} : sha256 différent du manifeste")
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def ensure_timm():
    import importlib
    import subprocess
    try:
        import timm
        ok = tuple(int(x) for x in timm.__version__.split(".")[:3]) >= (1, 0, 20)
    except ImportError:
        ok = False
    if not ok:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm>=1.0.20"], check=False)
        import timm
        importlib.reload(timm)
    return timm.__version__


# ---------------------------------------------------------------- images
def bucket_shape(w, h, area, patch):
    r = h / w
    rb = min(RATIOS, key=lambda x: abs(math.log(x / r)))
    hh = math.sqrt(area * rb)
    ww = area / hh
    return max(patch, round(hh / patch) * patch), max(patch, round(ww / patch) * patch)


def read_pyramid(pyr: Path, wanted: set[str]) -> dict[str, bytes]:
    """image_id → octets JPEG g1024 (archives tar de la pyramide d0, contrôle sha256 par fichier)."""
    index = {}
    for l in (pyr / "pyramid_index.jsonl").open(encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") == "ok" and "g1024" in r.get("levels", {}):
            for iid in r["image_ids"]:
                if iid in wanted:
                    index[iid] = (r["stem"], r["levels"]["g1024"])
    by_shard: dict[str, list] = {}
    for iid, (stem, lv) in index.items():
        by_shard.setdefault(lv["shard"], []).append((iid, stem, lv["sha256"]))
    out, bad = {}, 0
    for shard, rows in sorted(by_shard.items()):
        p = pyr / shard
        if not p.exists():
            continue
        with tarfile.open(p) as tf:
            for iid, stem, sha in rows:
                try:
                    b = tf.extractfile(f"g1024/{stem}.jpg").read()
                except KeyError:
                    bad += 1
                    continue
                if hashlib.sha256(b).hexdigest() != sha:
                    bad += 1
                    continue
                out[iid] = b
    log(event="pyramid", indexed=len(index), read=len(out), rejected=bad)
    return out


def shape_of(b: bytes, area: int, patch: int):
    from PIL import Image
    w, h = Image.open(io.BytesIO(b)).size                 # en-tête seulement
    return bucket_shape(w, h, area, patch)


def to_tensor(b: bytes, area: int, patch: int, mean, std):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    H, W = bucket_shape(im.width, im.height, area, patch)
    a = np.asarray(im.resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    a = (a - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1)).contiguous()


# ---------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + (α/r) · B A x ; W gelé (fp16), A et B entraînables (fp32), B initialisé à zéro."""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(y.dtype)


def add_lora(blocks, r: int) -> list[nn.Module]:
    wrapped = []
    for blk in blocks:
        for name, mod in list(blk.named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear):
                    lo = LoRALinear(child, r, 2.0 * r)
                    setattr(mod, cname, lo)
                    wrapped.append(lo)
    return wrapped


def set_lora(wrapped, on: bool):
    for w in wrapped:
        w.enabled = on


# ---------------------------------------------------------------- modèle découpé
class Split:
    def __init__(self, timm, name: str):
        self.m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True).eval()
        cfg = self.m.pretrained_cfg
        self.mean, self.std = cfg.get("mean"), cfg.get("std")
        self.patch = self.m.patch_embed.patch_size[0]
        self.npre = getattr(self.m, "num_prefix_tokens", 1)
        if DEV == "cuda":
            self.m.half()
        self.m.to(DEV)
        for p in self.m.parameters():
            p.requires_grad_(False)
        n = len(self.m.blocks)
        self.k = n - TAIL
        self.n_params = sum(p.numel() for p in self.m.parameters())

    def rope(self, H: int, W: int):
        r = self.m.rope
        return r.get_embed(shape=(H // self.patch, W // self.patch)) if r is not None else None

    @torch.no_grad()
    def head(self, x):
        x = self.m.patch_embed(x)
        x, rope = self.m._pos_embed(x)
        x = self.m.norm_pre(x)
        for blk in self.m.blocks[:self.k]:
            x = blk(x, rope=rope)
        return x

    def tail(self, x, H: int, W: int, ckpt: bool):
        rope = self.rope(H, W)
        if rope is not None:
            rope = rope.to(x.device)
        for blk in self.m.blocks[self.k:]:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(lambda t, b=blk: b(t, rope=rope), x, use_reentrant=False)
            else:
                x = blk(x, rope=rope)
        x = self.m.norm(x)
        cls, avg = x[:, 0].float(), x[:, self.npre:].float().mean(1)
        return torch.cat([F.normalize(cls, dim=-1), F.normalize(avg, dim=-1)], dim=-1)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    hw = {"cuda": torch.cuda.is_available(), "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
          "torch": torch.__version__, "timm": ensure_timm()}
    log(event="hardware", smoke=SMOKE, **hw)
    if not SMOKE and not hw["gpus"]:
        log(event="abort", reason="aucun GPU")
        sys.exit(2)
    import timm
    pyr = find_dir("READY.json", "dataset", "karolin-pyramid", "KAROLIN_PYRAMID")
    inp = find_dir("MANIFEST.json", "dataset", "karolin-e2b-inputs", "KAROLIN_INPUTS")
    man = json.loads((inp / "MANIFEST.json").read_text())
    ready = json.loads((pyr / "READY.json").read_text())
    if not ready.get("ready") or ready.get("smoke"):
        raise SystemExit("pyramide d0 non prête")
    A = load_module("karolin_adapter", inp / "adapter.py", man["files"]["adapter.py"])
    PR = load_module("karolin_protocol", inp / "protocol.py", man["files"]["protocol.py"])
    raw = (inp / "vision_items.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != man["files"]["vision_items.jsonl"]:
        raise SystemExit("vision_items.jsonl : sha256 différent du manifeste")
    items = [json.loads(l) for l in raw.decode("utf-8").splitlines()]
    jpg = read_pyramid(pyr, {it["image_id"] for it in items})
    its = [it for it in items if it["image_id"] in jpg]
    if MAX_ITEMS:
        # le sous-ensemble fumée garde des paires détail ↔ recto, pour exercer aussi la perte d'instance
        rectos = {it["witness"] for it in its if it["domain"] == "D"}
        paired = {it["witness"] for it in its if it["domain"] in "SO" and it["witness"] in rectos}
        first = [it for it in its if it["witness"] in paired][:MAX_ITEMS // 2]
        its = first + [it for it in its if it["witness"] not in paired][:MAX_ITEMS - len(first)]
    P = PR.labels(its)
    log(event="data", items=len(items), with_image=len(its), hold_fold=HOLD, git_commit=man.get("git_commit"),
        pyramid_manifest=ready.get("manifest_sha256"), train=int((P["trainable"] & (P["folds"] != HOLD)).sum()),
        queries=int((P["folds"] == HOLD).sum()))

    # 1. modèle découpé ; jetons des blocs gelés mis en cache (une passe)
    sp = Split(timm, MODEL)
    log(event="model", name=MODEL, params=sp.n_params, blocks=len(sp.m.blocks), tail=TAIL, area=AREA)
    t = time.time()
    order = {}
    for i, it in enumerate(its):                          # formes d'abord (en-têtes), tenseurs ensuite par lots
        order.setdefault(shape_of(jpg[it["image_id"]], AREA, sp.patch), []).append(i)
    shapes = [None] * len(its)
    cache = [None] * len(its)
    for shp, rows in order.items():
        for j in range(0, len(rows), SUB):
            chunk = rows[j:j + SUB]
            xb = torch.stack([to_tensor(jpg[its[i]["image_id"]], AREA, sp.patch, sp.mean, sp.std) for i in chunk])
            xb = xb.to(DEV, dtype=torch.float16 if DEV == "cuda" else torch.float32)
            tok = sp.head(xb).cpu()
            for i, tk in zip(chunk, tok):
                cache[i], shapes[i] = tk.clone(), shp
    del jpg
    log(event="cache", seconds=round(time.time() - t, 1), shapes=len(order),
        mb=round(sum(c.numel() * c.element_size() for c in cache) / 2**20, 1))

    def run_tail(idx, ckpt=False, grad=False):
        """Représentations [n(cls); n(avg)] des éléments idx (regroupés par forme), dans l'ordre de idx."""
        out = [None] * len(idx)
        by = {}
        for pos, i in enumerate(idx):
            by.setdefault(shapes[i], []).append((pos, i))
        for shp, rows in by.items():
            for j in range(0, len(rows), SUB):
                ch = rows[j:j + SUB]
                x = torch.stack([cache[i] for _, i in ch]).to(DEV)
                with torch.set_grad_enabled(grad):
                    z = sp.tail(x, shp[0], shp[1], ckpt)
                for (pos, _), zz in zip(ch, z):
                    out[pos] = zz
        return torch.stack(out)

    @torch.no_grad()
    def all_reps():
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            return torch.cat([run_tail(list(range(j, min(j + 256, len(its))))).float().cpu()
                              for j in range(0, len(its), 256)]).numpy()

    # 2. gelé + adaptateur E2a (même code que E2a, entraîné sur les plis ≠ HOLD)
    Z = all_reps().astype(np.float32)
    trmask = P["trainable"] & (P["folds"] != HOLD)
    cfg = A.TrainCfg(epochs=6 if SMOKE else 60)
    t = time.time()
    m_ad, hist_ad = A.train_adapter(Z, P["sov"], P["typ"], P["years"], P["groups"], P["inst_pairs"], trmask, cfg,
                                    domains=P["dom_int"])
    log(event="adapter_e2a", seconds=round(time.time() - t, 1), final=hist_ad[-1])
    E_frozen, E_adapter = A.l2n_np(Z), A.embed(m_ad, Z)

    # 3. LoRA (blocs de queue) + tête, entraînées conjointement
    wrapped = add_lora(sp.m.blocks[sp.k:], LORA_R)
    head = A.Adapter(Z.shape[1], cfg.d_hidden, cfg.d_out).to(DEV)
    lora_params = [p for w in wrapped for p in (w.A, w.B)]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 1e-4, "weight_decay": 0.0},
                             {"params": head.parameters(), "lr": 1e-3, "weight_decay": cfg.wd}])
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    idx_train = np.where(trmask)[0]
    pairs = [(a, b) for a, b in P["inst_pairs"] if trmask[a] and trmask[b]]
    sov_t, typ_t = torch.from_numpy(P["sov"]).to(DEV), torch.from_numpy(P["typ"]).to(DEV)
    yr_t, gr_t, dm_t = (torch.from_numpy(P[k]).to(DEV) for k in ("years", "groups", "dom_int"))
    steps_ep = max(1, math.ceil(len(idx_train) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=EPOCHS * steps_ep)
    budget_s = BUDGET_H * 3600 - (time.time() - T0) - (60 if SMOKE else 600)    # réserve : évaluation + sauvegarde
    t_train, hist, stopped, n_inst_steps = time.time(), [], None, 0
    for ep in range(EPOCHS):
        head.train()
        perm = rng.permutation(idx_train)
        tot = {"loss": 0.0, "sov": 0.0, "type": 0.0, "time": 0.0, "inst": 0.0}
        for k in range(steps_ep):
            b = perm[k * BATCH:(k + 1) * BATCH]
            bset = set(b.tolist())
            bp = [(a, c) for a, c in pairs if a in bset or c in bset][:BATCH]
            extra = sorted({x for p in bp for x in p} - bset)
            b = np.concatenate([b, np.array(extra, dtype=int)]) if extra else b
            pos = {int(x): i for i, x in enumerate(b)}
            bt = torch.from_numpy(b).to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                z = run_tail(b.tolist(), ckpt=DEV == "cuda", grad=True)
            e = head(z.float())
            l_sov = A.supcon_grouped(e, sov_t[bt], gr_t[bt], cfg.tau)
            l_typ = A.supcon_grouped(e, typ_t[bt], gr_t[bt], cfg.tau)
            l_time = e.new_zeros(())
            db = dm_t[bt]
            for dval in torch.unique(db):
                mk = db == dval
                l_time = l_time + A.temporal_soft(e[mk], yr_t[bt][mk], gr_t[bt][mk], cfg.tau, cfg.sigma_years)
            pa = torch.tensor([pos[a] for a, c in bp], dtype=torch.long, device=DEV)
            pb = torch.tensor([pos[c] for a, c in bp], dtype=torch.long, device=DEV)
            l_inst = A.instance_infonce(e, pa, pb, cfg.tau) if len(bp) else e.new_zeros(())
            n_inst_steps += bool(len(bp))
            loss = cfg.lam_sov * l_sov + cfg.lam_type * l_typ + cfg.lam_time * l_time + cfg.lam_inst * l_inst
            if not loss.requires_grad:                    # lot sans paire utilisable (ex. dernier lot d'un élément)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for n_, v in (("loss", loss), ("sov", l_sov), ("type", l_typ), ("time", l_time), ("inst", l_inst)):
                tot[n_] += float(v) / steps_ep
            if time.time() - t_train > budget_s:
                stopped = f"budget atteint à l'époque {ep}, pas {k + 1}/{steps_ep}"
                break
        hist.append({"epoch": ep, **{k_: round(v, 4) for k_, v in tot.items()}, "s": round(time.time() - t_train, 1)})
        log(event="lora_epoch", **hist[-1])
        if stopped:
            log(event="stop", reason=stopped)
            break
    log(event="inst_steps", steps_with_pairs=n_inst_steps, pairs_train=len(pairs))
    if SMOKE and pairs and not n_inst_steps:
        raise SystemExit("fumée : la perte d'instance n'a jamais été calculée")
    head.eval()
    with torch.no_grad():
        E_lora = A.l2n_np(head(torch.from_numpy(all_reps()).to(DEV)).cpu().numpy())

    # 4. évaluation sur les requêtes du pli HOLD (mêmes requêtes, même mémoire pour les trois variantes)
    per = {}
    res = {}
    for name, E in (("frozen", E_frozen), ("adapter", E_adapter), ("lora", E_lora)):
        per[name] = PR.eval_fold(E, P, HOLD, A.knn_cls_eval, A.knn_year_eval, A.retrieval_eval)
        res[name] = PR.summarize(per[name], A.boot)
        log(event=f"eval_{name}", **{k: v for k, v in res[name].items()})
    metric = {"T1_seal_sovereign_top1_knn": ("T1_k", "T1_g"), "T3_doc_type_top1_knn": ("T3_k", "T3_g"),
              "T4_doc_sovereign_top1_knn": ("T4_k", "T4_g"), "T2_doc_date_mae_years": ("T2_e", "T2_g")}
    gains = {}
    for ref in ("adapter", "frozen"):
        g = {}
        for mname, (kv, kg) in metric.items():
            g[mname] = A.boot(per["lora"][kv].astype(float) - per[ref][kv].astype(float), per["lora"][kg])
        for mname, thr in (("T5_detail_to_recto_R@1", 1), ("T5_R@10", 10)):
            g[mname] = A.boot((per["lora"]["T5_r"] <= thr).astype(float) - (per[ref]["T5_r"] <= thr).astype(float),
                              per["lora"]["T5_g"])
        gains[f"lora_minus_{ref}"] = g
    log(event="gains", **gains)
    torch.save({"lora": {f"{i}": {"A": w.A.detach().cpu(), "B": w.B.detach().cpu()} for i, w in enumerate(wrapped)},
                "head": head.state_dict(), "model": MODEL, "tail": TAIL, "r": LORA_R, "area": AREA,
                "trained_on": "plis ≠ 0 (entraînables)", "cfg": cfg.__dict__}, WORK / "e2b_model.pt")
    out = {"model": MODEL, "hardware": hw, "smoke": SMOKE, "tail": TAIL, "lora_r": LORA_R, "area": AREA,
           "epochs_run": len(hist), "stopped": stopped, "hold_fold": HOLD, "n_items": len(its),
           "inputs": {"git_commit": man.get("git_commit"), "files": man["files"], "pyramid": ready.get("manifest_sha256")},
           "results": res, "gains_paired": gains, "lora_history": hist, "adapter_history_last": hist_ad[-1],
           "elapsed_s": round(time.time() - T0, 1)}
    (WORK / "e2b_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(event="done", elapsed_s=out["elapsed_s"])


if __name__ == "__main__":
    main()
