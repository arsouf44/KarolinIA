import json
import sqlite3

import pytest

from karolin.kb import corrections as C


def _db():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE sovereign (id TEXT)")
    con.execute("CREATE TABLE seal_type (id TEXT, sovereign_id TEXT, provenance TEXT, raw_json TEXT)")
    con.execute("INSERT INTO sovereign VALUES ('raoul')")
    con.execute("INSERT INTO seal_type VALUES ('douet:30', NULL, 'site', '{}')")
    return con


def test_shipped_corrections_apply_and_are_idempotent():
    con = _db()
    cs = [c for c in C.load() if c["target"] == "seal_type:douet:30"]
    assert cs and cs[0]["argument"] and cs[0]["objections"] and cs[0]["to_check"]
    C.apply(con, cs); C.apply(con, cs)
    sov, prov = con.execute("SELECT sovereign_id, provenance FROM seal_type").fetchone()
    assert sov == "raoul" and prov.count("correction:C-001") == 1


def test_changed_catalogue_is_refused():
    con = _db()
    con.execute("UPDATE seal_type SET sovereign_id='autre'")
    with pytest.raises(ValueError):
        C.apply(con, C.load())
