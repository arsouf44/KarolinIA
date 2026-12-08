"""Rubriques du site hors notices versées dans la mémoire (instantané figé, en dépôt)."""
import sqlite3

import pytest

from karolin.kb import site_extras


@pytest.fixture(scope="module")
def con():
    if not (site_extras.SNAP / "json" / "tresors.json").exists():
        pytest.skip("instantané du site absent")
    c = sqlite3.connect(":memory:")
    site_extras.ingest(c)
    return c


def test_every_rubric_is_ingested(con):
    kinds = dict(con.execute("SELECT kind, count(*) FROM site_entry GROUP BY 1"))
    assert kinds["souscription"] == 52 and kinds["tresor"] == 20 and kinds["portrait"] == 25
    assert kinds["article"] == 6


def test_subscription_keeps_reading_translation_and_bio(con):
    (txt,) = con.execute("SELECT text FROM site_entry WHERE id='souscription:R'").fetchone()
    assert "Chlodovius" in txt and "j'ai souscrit" in txt and "Nanthilde" in txt


def test_sigillary_objects_are_searchable(con):
    ids = {r[0] for r in con.execute("SELECT id FROM fts_site WHERE fts_site MATCH 'sigillaire'")}
    assert {"tresor:radegonde", "tresor:anneau-saint-louis"} <= ids


def test_ingest_is_idempotent(con):
    n = con.execute("SELECT count(*) FROM fts_site").fetchone()[0]
    site_extras.ingest(con)
    assert con.execute("SELECT count(*) FROM fts_site").fetchone()[0] == n
