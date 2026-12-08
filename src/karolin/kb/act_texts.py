"""Textes latins et traductions françaises des actes (`textes.js` de l'archive complète du site).

`textes.js` n'est plus servi par le site en ligne. Il figure dans l'archive `telechargements/karolin-site-complet.zip`
du bucket R2 (2026-11-20). Il donne pour 321 actes :
- le texte latin établi (`lat`) et la traduction française (`fr`) ;
- l'édition suivie (`ed`, `url`) et l'état du texte (`st` : complet, partiel…) ;
- les remarques d'établissement (`rq`).

L'entrée est lue seule, par requêtes partielles en lecture (répertoire central du zip, puis en-tête local, puis données
compressées). Elle n'est jamais téléchargée en entier ni modifiée. Les textes restent hors dépôt
(`data/acts/site_textes/`, ignoré par git). Le dépôt ne garde que l'empreinte.

Usage :
  python -m karolin.kb.act_texts fetch     # extrait textes.js de l'archive R2 (lecture seule)
  python -m karolin.kb.act_texts ingest    # table act_text + index plein texte fts_act_text
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
URL = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/telechargements/karolin-site-complet.zip"
ENTRY = "karolin/data/textes.js"
OUT = ROOT / "data/acts/site_textes"
DB = ROOT / "knowledge/karolin.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS act_text (
  witness_id TEXT PRIMARY KEY, latin TEXT, french TEXT, edition TEXT, edition_url TEXT, state TEXT, remarks TEXT,
  extra_json TEXT, provenance TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_act_text USING fts5(witness_id UNINDEXED, latin, french, remarks);
"""


def _central_directory(h, url: str) -> dict[str, dict]:
    st, hd, _ = h.request(url, "HEAD")
    size = int(hd["Content-Length"])
    st, _, tail = h.request(url, headers={"Range": f"bytes={max(0, size - 131072)}-{size - 1}"})
    j = tail.rfind(b"PK\x06\x06")
    if j >= 0:
        n, cdsize, cdoff = struct.unpack("<QQQ", tail[j + 32:j + 56])
    else:
        i = tail.rfind(b"PK\x05\x06")
        n, cdsize, cdoff = struct.unpack("<HII", tail[i + 10:i + 20])
    st, _, cd = h.request(url, headers={"Range": f"bytes={cdoff}-{cdoff + cdsize - 1}"}, timeout=600)
    ents, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10:p + 12])[0]
        crc, csz, usz = struct.unpack("<III", cd[p + 16:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nl].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nl:p + 46 + nl + el], 0
        while q < len(extra):
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[q + 4:q + 4 + hl]))
                if usz == 0xFFFFFFFF: usz = vals.pop(0)
                if csz == 0xFFFFFFFF: csz = vals.pop(0)
                if off == 0xFFFFFFFF: off = vals.pop(0)
            q += 4 + hl
        ents[name] = {"method": meth, "crc": crc, "csize": csz, "usize": usz, "offset": off}
        p += 46 + nl + el + cl
    return ents


def read_entry(name: str, url: str = URL) -> bytes:
    """Une entrée du zip distant, par requêtes partielles ; CRC-32 et taille vérifiés."""
    from karolin.sources import readonly_http as h
    e = _central_directory(h, url)[name]
    st, _, lh = h.request(url, headers={"Range": f"bytes={e['offset']}-{e['offset'] + 29}"})
    nl, el = struct.unpack("<HH", lh[26:30])
    start = e["offset"] + 30 + nl + el
    st, _, raw = h.request(url, headers={"Range": f"bytes={start}-{start + e['csize'] - 1}"}, timeout=600)
    data = raw if e["method"] == 0 else zlib.decompress(raw, -15)
    if len(data) != e["usize"] or zlib.crc32(data) & 0xFFFFFFFF != e["crc"]:
        raise RuntimeError(f"{name} : taille ou CRC-32 non conforme")
    return data


def fetch(out: Path = OUT) -> dict:
    data = read_entry(ENTRY)
    out.mkdir(parents=True, exist_ok=True)
    (out / "textes.js").write_bytes(data)
    js = ("const fs=require('fs'),vm=require('vm');const c={};vm.createContext(c);"
          "vm.runInContext(fs.readFileSync(process.argv[1],'utf8')+';globalThis.__o=TEXTES;',c,{timeout:20000});"
          "process.stdout.write(JSON.stringify(c.__o));")
    r = subprocess.run(["node", "-e", js, str(out / "textes.js")], capture_output=True, check=True)
    (out / "textes.json").write_bytes(r.stdout)
    meta = {"source": URL, "entry": ENTRY, "archive_date": "2026-11-20", "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "acts": len(json.loads(r.stdout))}
    (out / "SOURCE.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def ingest(con: sqlite3.Connection, src: Path = OUT) -> dict:
    if not (src / "textes.json").exists():
        return {"act_texts": 0, "absent": str(src / "textes.json")}
    meta = json.loads((src / "SOURCE.json").read_text(encoding="utf-8"))
    T = json.loads((src / "textes.json").read_text(encoding="utf-8"))
    con.executescript(SCHEMA)
    con.execute("DELETE FROM fts_act_text")
    prov = f"karolin-site-complet.zip@{meta['archive_date']}:{ENTRY} (sha256 {meta['sha256'][:16]})"
    for wid, v in T.items():
        extra = {k: x for k, x in v.items() if k not in ("lat", "fr", "ed", "url", "st", "rq")}
        con.execute("INSERT OR REPLACE INTO act_text VALUES (?,?,?,?,?,?,?,?,?)", (
            wid, v.get("lat"), v.get("fr"), v.get("ed"), v.get("url"), v.get("st"), v.get("rq"),
            json.dumps(extra, ensure_ascii=False), prov))
        con.execute("INSERT INTO fts_act_text VALUES (?,?,?,?)", (wid, v.get("lat") or "", v.get("fr") or "", v.get("rq") or ""))
    con.commit()
    return {"act_texts": len(T), "sha256": meta["sha256"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "ingest"])
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(json.dumps(fetch(), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(ingest(sqlite3.connect(a.db)), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
