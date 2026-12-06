"""Inventaire en lecture seule du bucket R2 `karolin-images` via l'API REST Cloudflare.

Produit data/manifests/r2_objects.jsonl : une ligne par objet (clé, taille, etag,
date, type MIME). Aucune écriture côté Cloudflare (voir readonly_http).

Usage : python -m karolin.sources.r2_inventory [--bucket karolin-images] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import readonly_http as h

API = "https://api.cloudflare.com/client/v4/accounts/{acct}/r2/buckets/{bucket}/objects"


def iter_objects(bucket: str, per_page: int = 1000, prefix: str | None = None):
    acct = os.environ["CF_ACCOUNT_ID"]
    base = API.format(acct=acct, bucket=bucket)
    cursor = None
    page = 0
    while True:
        q = f"?per_page={per_page}"
        if prefix:
            q += f"&prefix={h.quote(prefix)}"
        if cursor:
            q += f"&cursor={h.quote(cursor)}"
        d = h.get_json(base + q, headers=h.cloudflare_headers(), timeout=120)
        if not d.get("success"):
            raise RuntimeError(f"Cloudflare API error: {d.get('errors')}")
        for o in d.get("result", []):
            yield o
        page += 1
        info = d.get("result_info") or {}
        if not info.get("is_truncated"):
            break
        cursor = info.get("cursor")
        if page % 10 == 0:
            print(f"  … page {page}", file=sys.stderr, flush=True)
        time.sleep(0.2)  # limitation volontaire du débit


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="karolin-images")
    ap.add_argument("--out", default="data/manifests/r2_objects.jsonl")
    ap.add_argument("--prefix", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    n = 0
    total = 0
    with tmp.open("w", encoding="utf-8") as f:
        for o in iter_objects(a.bucket, prefix=a.prefix):
            rec = {
                "key": o["key"],
                "size": o.get("size"),
                "etag": o.get("etag"),
                "last_modified": o.get("last_modified"),
                "content_type": (o.get("http_metadata") or {}).get("contentType"),
                "storage_class": o.get("storage_class"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            total += rec["size"] or 0
    tmp.replace(out)
    print(json.dumps({"bucket": a.bucket, "objects": n, "bytes": total,
                      "gb": round(total / 1e9, 3), "out": str(out)}))


if __name__ == "__main__":
    main()
