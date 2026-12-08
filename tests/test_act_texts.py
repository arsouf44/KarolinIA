"""Textes latins et traductions des actes : lecture d'une entrée de zip et versement dans la mémoire."""
import io
import sqlite3
import struct
import zipfile
import zlib

import pytest

from karolin.kb import act_texts


def test_ingest_from_extracted_files(tmp_path):
    import json
    (tmp_path / "textes.json").write_text(json.dumps({"K-1-4": {"lat": "Chlothacharius rex Francorum", "fr": "Clotaire, roi",
                                                                "ed": "Kölzer n° 22", "url": "u", "st": "partiel", "rq": "lacunes",
                                                                "caro": True}}))
    (tmp_path / "SOURCE.json").write_text(json.dumps({"archive_date": "2026-11-20", "sha256": "ab" * 32}))
    con = sqlite3.connect(":memory:")
    assert act_texts.ingest(con, tmp_path)["act_texts"] == 1
    assert act_texts.ingest(con, tmp_path)["act_texts"] == 1          # idempotent
    (st, extra), = con.execute("SELECT state, extra_json FROM act_text")
    assert st == "partiel" and json.loads(extra) == {"caro": True}
    assert con.execute("SELECT count(*) FROM fts_act_text WHERE fts_act_text MATCH 'Chlothacharius'").fetchone()[0] == 1


def test_read_entry_by_ranges_checks_crc(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("karolin/a.txt", b"x" * 10)
        z.writestr("karolin/data/textes.js", b"var TEXTES={};" * 50)
    blob = buf.getvalue()

    class H:
        @staticmethod
        def request(url, method="GET", headers=None, timeout=60):
            if method == "HEAD":
                return 200, {"Content-Length": str(len(blob))}, b""
            a, b = headers["Range"].split("=")[1].split("-")
            return 206, {}, blob[max(0, int(a)):int(b) + 1]

    import karolin.sources.readonly_http as real
    monkeypatch.setattr(real, "request", H.request)
    assert act_texts.read_entry("karolin/data/textes.js", "http://x") == b"var TEXTES={};" * 50
