"""Construction des index de similarité visuelle servis par l'API / MCP (`similar_images`).

Entrée : plongements globaux E1 (`emb_<modèle>_global_{cls,avg}.npy` + ids), optionnellement
projetés par un KAROLIN-Adapter entraîné (fichier .pt de run_e2a.py --save-model).
Sortie : knowledge/index/<nom>/
  emb.npy        float16, L2-normalisé (gitignoré ; publié avec sha256)
  ids.json       identifiants d'images (ordre des lignes)
  reference.json booléens : l'image peut-elle servir de RÉFÉRENCE ? (False pour les images à
                 droits restreints, qui restent interrogeables comme requêtes — PROTOCOL.md §2)
  meta.json      modèle, clés, adaptateur (sha256), source (sha256 des .npy), date, effectifs

Usage :
  python -m karolin.vision.index --emb-dir E1_OUT --keys dinov3L:cls,dinov3L:avg --name dinov3L
  python -m karolin.vision.index --emb-dir E1_OUT --adapter models/karolin_adapter_v0.pt --name karolin_v0
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def l2n(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_concat(emb_dir: Path, keys: list[str]):
    parts, sources = [], {}
    for key in keys:
        model, kind = key.split(":")
        f = emb_dir / f"emb_{model}_global_{kind}.npy"
        ids = json.loads((emb_dir / f"emb_{model}_global_ids.json").read_text())
        parts.append(({m: i for i, m in enumerate(ids)}, l2n(np.load(f))))
        sources[f.name] = sha256_file(f)
    common = [i for i in parts[0][0] if all(i in p for p, _ in parts)]
    Z = np.concatenate([X[[p[i] for i in common]] for p, X in parts], axis=1)
    return common, Z, sources


def build(emb_dir: Path, name: str, keys: list[str] | None = None, adapter: Path | None = None,
          db: Path = ROOT / "knowledge" / "karolin.db", out_root: Path = ROOT / "knowledge" / "index") -> dict:
    meta = {"name": name, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if adapter:
        import torch
        from karolin.vision.adapter import Adapter
        ck = torch.load(adapter, map_location="cpu", weights_only=True)
        keys = ck["keys"]
        ids, Z, sources = load_concat(emb_dir, keys)
        m = Adapter(ck["d_in"], **{k: ck["cfg"][k] for k in ("d_hidden", "d_out") if k in ck["cfg"]})
        m.load_state_dict(ck["state_dict"]); m.eval()
        with torch.no_grad():
            E = m(torch.from_numpy(Z)).numpy()
        meta.update(model="KAROLIN-Adapter", adapter=str(adapter), adapter_sha256=sha256_file(adapter))
    else:
        ids, Z, sources = load_concat(emb_dir, keys)
        E = Z
        meta.update(model="fondation gelée")
    E = l2n(E)
    con = sqlite3.connect(db)
    restricted = {r[0] for r in con.execute("SELECT id FROM image WHERE rights_class='restricted_photographer_copyright'")}
    reference = [i not in restricted for i in ids]
    d = out_root / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "emb.npy", E.astype(np.float16))
    (d / "ids.json").write_text(json.dumps(ids))
    (d / "reference.json").write_text(json.dumps(reference))
    meta.update(keys=keys, sources_sha256=sources, n=len(ids), n_reference=int(sum(reference)),
                dim=int(E.shape[1]), emb_sha256=sha256_file(d / "emb.npy"),
                epistemic_status="résultat_experimental : similarité de représentation, pas une identification")
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--keys", default=None)
    ap.add_argument("--adapter", default=None, type=Path)
    ap.add_argument("--default", action="store_true", help="copier aussi sous knowledge/index/default")
    a = ap.parse_args(argv)
    meta = build(a.emb_dir, a.name, a.keys.split(",") if a.keys else None, a.adapter)
    if a.default:
        meta_d = build(a.emb_dir, "default", a.keys.split(",") if a.keys else None, a.adapter)
        meta["default_copy"] = meta_d["emb_sha256"]
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
