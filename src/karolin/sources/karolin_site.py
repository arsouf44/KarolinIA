"""Instantané versionné des données publiques du site Karolin (lecture seule).

Télécharge les fichiers de données référencés par la page d'accueil, les convertit
en JSON (évaluation isolée par Node.js, sans exécution du code d'interface) et écrit :
  data/sources/karolin_site/<date>/raw/…      fichiers bruts
  data/sources/karolin_site/<date>/json/…     JSON normalisé
  data/sources/karolin_site/<date>/MANIFEST.json  (sha256, taille, URL, date)

Usage : python -m karolin.sources.karolin_site [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

from . import readonly_http as h

SITE = "https://karolin-cf9.pages.dev/"
DATA_FILES = [
    "data/actes.js", "data/actes.csv", "data/biblio.js", "data/douet.js",
    "data/genealogie.js", "data/portraits.js", "data/souscriptions.js",
    "data/souverains.js", "data/tresors.js", "assets/articles.js",
]

NODE_DUMP = r"""
const fs=require('fs'),vm=require('vm');
const src=fs.readFileSync(process.argv[1],'utf8');
const names=[...src.matchAll(/^(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=/gm)].map(m=>m[1]);
const ctx={}; vm.createContext(ctx);
vm.runInContext(src+'\n;globalThis.__out={'+names.map(n=>`${n}:typeof ${n}!=='undefined'?${n}:null`).join(',')+'};',ctx,{timeout:20000});
process.stdout.write(JSON.stringify(ctx.__out));
"""


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def snapshot(root: Path, date: str) -> dict:
    out = root / date
    raw, js = out / "raw", out / "json"
    raw.mkdir(parents=True, exist_ok=True)
    js.mkdir(parents=True, exist_ok=True)
    status, _, home = h.request(SITE)
    assert status == 200, status
    (raw / "index.html").write_bytes(home)
    versions = dict(re.findall(rb'(data/[a-z]+\.js|assets/[a-z]+\.js)\?v=([0-9a-f]+)', home))
    manifest = {"site": SITE, "retrieved": dt.datetime.now(dt.timezone.utc).isoformat(),
                "files": {"index.html": {"sha256": sha256(home), "bytes": len(home)}}}
    for rel in DATA_FILES:
        st, _, body = h.request(SITE + rel, timeout=120)
        if st != 200:
            manifest["files"][rel] = {"error": st}
            continue
        p = raw / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        entry = {"url": SITE + rel, "sha256": sha256(body), "bytes": len(body),
                 "site_version": versions.get(rel.encode(), b"").decode() or None}
        if rel.endswith(".js"):
            res = subprocess.run(["node", "-e", NODE_DUMP, str(p)], capture_output=True, timeout=120)
            if res.returncode == 0:
                jp = js / (Path(rel).stem + ".json")
                jp.write_bytes(res.stdout)
                entry["json"] = str(jp.relative_to(out))
                entry["json_sha256"] = sha256(res.stdout)
            else:
                entry["json_error"] = res.stderr.decode()[:500]
        manifest["files"][rel] = entry
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--root", default="data/sources/karolin_site")
    a = ap.parse_args(argv)
    m = snapshot(Path(a.root), a.date)
    print(json.dumps({k: (v.get("bytes"), v.get("json_error", "")[:80]) for k, v in m["files"].items()},
                     ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
