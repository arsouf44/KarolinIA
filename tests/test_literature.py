"""Littérature : identifiants HAL, droits, vérification des citations sur texte intégral.

Les pages insérées ici sont des données de TEST (copie temporaire de la base), jamais versées
dans la mémoire du projet.
"""
import shutil
import sqlite3

from karolin.epistemic.verifier import Verifier
from karolin.sources.hal import hal_id_from_url, rights_for


def test_hal_ids():
    assert hal_id_from_url("https://hal.science/hal-00512599v1") == "hal-00512599"
    assert hal_id_from_url("https://theses.hal.science/tel-03506252v1/document") == "tel-03506252"
    assert hal_id_from_url("https://archive.org/details/recueildesactes00halpgoog") is None


def test_rights_mapping():
    assert rights_for({"submitType_s": "notice"})["C"] == "notice"
    cc = rights_for({"submitType_s": "file", "fileMain_s": "x", "licence_s": "https://creativecommons.org/licenses/by/4.0/"})
    assert cc["E"].startswith("oui")
    dflt = rights_for({"submitType_s": "file", "fileMain_s": "x", "licence_s": "https://about.hal.science/hal-authorisation-v1/"})
    assert dflt["E"] != "oui" and dflt["R"] == "non"


def _db_with_page(db_path, tmp_path):
    p = tmp_path / "kb.db"
    shutil.copy(db_path, p)
    con = sqlite3.connect(p)
    pub = con.execute("SELECT id FROM publication ORDER BY id LIMIT 1").fetchone()[0]
    other = con.execute("SELECT id FROM publication WHERE id NOT IN (SELECT publication_id FROM literature_page) "
                        "AND id != ? ORDER BY id LIMIT 1", (pub,)).fetchone()[0]
    con.execute("DELETE FROM literature_page WHERE publication_id=?", (pub,))
    con.execute("INSERT INTO literature_page VALUES (?,?,?,?,?,?)",
                (pub, 1, "Introduction.", "test", None, None))
    con.execute("INSERT INTO literature_page VALUES (?,?,?,?,?,?)",
                (pub, 2, "Le monogramme est complété par le roi lui-\nmême, selon l’hypothèse classique.", "test", None, "12"))
    con.commit(); con.close()
    return str(p), pub, other


def _ev(pub, quote, page=None):
    e = {"stance": "soutient", "ref_type": "publication", "ref_id": pub, "quote": quote}
    if page is not None:
        e["page"] = page
    return {"id": "t", "statement": "s", "kind": "interpretation_historiographique", "evidence": [e]}


def test_quote_found_across_hyphenation_and_apostrophe(db_path, tmp_path):
    db, pub, _ = _db_with_page(db_path, tmp_path)
    v = Verifier(db).verify(_ev(pub, "complété par le roi lui-même, selon l'hypothèse classique", page=2))
    assert v.validated, [c.detail for c in v.checks]


def test_quote_wrong_page_rejected_with_hint(db_path, tmp_path):
    db, pub, _ = _db_with_page(db_path, tmp_path)
    v = Verifier(db).verify(_ev(pub, "complété par le roi", page=1))
    c = [c for c in v.checks if c.code == "V2_quote"][0]
    assert not c.ok and "p. 2" in c.detail


def test_invented_quote_in_literature_rejected(db_path, tmp_path):
    db, pub, _ = _db_with_page(db_path, tmp_path)
    assert not Verifier(db).verify(_ev(pub, "le monogramme n'était jamais complété")).validated


def test_quote_without_acquired_text_is_unverifiable(db_path, tmp_path):
    db, _, other = _db_with_page(db_path, tmp_path)
    v = Verifier(db).verify(_ev(other, "une phrase quelconque attribuée à l'auteur"))
    c = [c for c in v.checks if c.code == "V2_quote"][0]
    assert not c.ok and "NON ACQUIS" in c.detail
