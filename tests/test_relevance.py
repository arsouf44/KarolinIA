"""Pertinence de la littérature (karolin.training.relevance) et pondération du corpus v1."""
import collections
import sqlite3

from karolin.training import relevance as R
from karolin.training import text_corpus as TC

DIPLO = ("Le diplôme carolingien porte le monogramme du roi, la recognition du notaire ad vicem de "
         "l'archichapelain et le sceau plaqué. Actum Compendio palatio. Data VII idus junii. ") * 6
MODERN = ("La révolution industrielle et le chemin de fer transforment la vie ouvrière au XIXe siècle, "
          "en 1848 comme en 1871 et en 1905. ") * 6


def test_domain_page_outscores_modern_page():
    assert R.score_page(DIPLO)["score"] >= 12 > 1 > R.score_page(MODERN)["score"]


def test_smoothing_lifts_an_isolated_low_page_inside_a_domain_work():
    pages = [(i, R.score_page(DIPLO)) for i in range(5)]
    pages[2] = (2, R.score_page("Table des matières. " * 20))
    recs, share = R.assign_publication(pages, "volume")
    assert share >= R.SHARE_STRONG
    assert recs[2]["raw_tier"] == "hors_sujet" and recs[2]["tier"] in R.RELEVANT


def test_no_floor_for_a_modern_volume():
    recs, share = R.assign_publication([(i, R.score_page(MODERN)) for i in range(5)], "volume")
    assert share == 0 and {r["tier"] for r in recs} == {"hors_sujet"}


def test_edition_category_keeps_peripheral_floor():
    assert R.tier(-5.0, "édition de sources") == "peripherique"
    assert R.tier(-5.0, "volume") == "hors_sujet"


def _db(tmp_path):
    con = sqlite3.connect(tmp_path / "kb.db")
    con.execute("CREATE TABLE publication (id TEXT, authors TEXT, title TEXT, venue TEXT, year TEXT, rights TEXT)")
    con.execute("CREATE TABLE literature_page (publication_id TEXT, page INT, label TEXT, text TEXT, source TEXT)")
    con.execute("INSERT INTO publication VALUES ('pub:x', 'A', 'T', 'V', '1900', '{\"E\": \"oui\"}')")
    for p, t in enumerate([DIPLO, DIPLO, MODERN, MODERN]):
        con.execute("INSERT INTO literature_page VALUES ('pub:x', ?, NULL, ?, 'ia')", (p, f"{t} (page {p})"))  # pages distinctes : pas de dédoublonnage
    con.commit()
    con.row_factory = sqlite3.Row
    return con


def test_corpus_segments_never_mix_tiers(tmp_path):
    con = _db(tmp_path)
    rel = {("pub:x", 0): "coeur", ("pub:x", 1): "coeur", ("pub:x", 2): "hors_sujet", ("pub:x", 3): "hors_sujet"}
    segs = list(TC.literature_segments(con, collections.Counter(), set(), relevance=rel))
    assert [(s["ref"]["pages"], s["relevance"], s["weight"]) for s in segs] == [
        ([0, 1], "coeur", 1.0), ([2, 3], "hors_sujet", 0.0)]
    assert [TC.priority(s) for s in segs] == [1, 4]


def test_v0_segments_unchanged_without_relevance(tmp_path):
    con = _db(tmp_path)
    segs = list(TC.literature_segments(con, collections.Counter(), set()))
    assert len(segs) == 1 and "relevance" not in segs[0] and TC.priority(segs[0]) == 1
