"""Corpus d'entraînement texte v0 et repérage des cotes : règles de droits, dédoublonnage, partitions,
fidélité des fiches. Les pages insérées ici sont des données de TEST (copie temporaire de la base)."""
import json
import shutil
import sqlite3

from karolin.kb.edition_links import ANY
from karolin.training import text_corpus


def _db(db_path, tmp_path):
    p = tmp_path / "kb.db"
    shutil.copy(db_path, p)
    con = sqlite3.connect(p)
    con.execute("DELETE FROM literature_page")
    ok = json.dumps({"C": "oui", "S": "oui", "E": "oui (test)", "R": "non"})
    no = json.dumps({"C": "oui", "S": "oui", "E": "exception TDM recherche à confirmer", "R": "non"})
    con.execute("INSERT INTO publication (id, title, raw_json, provenance, rights) VALUES ('pub:t-ok','Titre A','{}','test',?)", (ok,))
    con.execute("INSERT INTO publication (id, title, raw_json, provenance, rights) VALUES ('pub:t-dup','Titre B','{}','test',?)", (ok,))
    con.execute("INSERT INTO publication (id, title, raw_json, provenance, rights) VALUES ('pub:t-no','Titre C','{}','test',?)", (no,))
    page = "Le sceau plaqué du diplôme porte un buste de face ; la légende est lue par l'éditeur. " * 3
    con.execute("INSERT INTO literature_page VALUES ('pub:t-ok',1,?, 'test:a', NULL, '12')", (page,))
    con.execute("INSERT INTO literature_page VALUES ('pub:t-dup',1,?, 'test:b', NULL, NULL)", (page,))   # même texte
    con.execute("INSERT INTO literature_page VALUES ('pub:t-no',1,?, 'test:c', NULL, NULL)", ("Texte réservé. " * 20,))
    con.commit()
    con.close()
    return p


def test_corpus_rights_dedup_and_splits(db_path, tmp_path, monkeypatch):
    monkeypatch.setattr(text_corpus, "ROOT", tmp_path)          # le manifeste de test reste hors du dépôt
    p = _db(db_path, tmp_path)
    m = text_corpus.build(p, tmp_path / "out", None)
    rows = [json.loads(l) for s in ("train", "val", "test") for l in (tmp_path / "out" / f"{s}.jsonl").open()]
    lit = [r for r in rows if r["kind"] == "littérature"]
    pubs = {r["ref"]["publication_id"] for r in lit}
    assert "pub:t-no" not in pubs                                # pas de droit E = oui → exclu
    assert len(pubs & {"pub:t-ok", "pub:t-dup"}) == 1            # page identique comptée une fois
    assert m["exclusions"]["pages en double (texte identique)"] == 1
    assert all(v == 0 for v in m["publication_leakage_between_splits"].values())
    assert all(r["rights_E"].startswith("oui") for r in rows)
    seg = next(r for r in lit if r["ref"]["publication_id"] == "pub:t-ok") if "pub:t-ok" in pubs else lit[0]
    assert "[p. 12]" in seg["text"] or "[f. 1]" in seg["text"]   # repère de page pour la citation


def test_witness_card_never_fills_empty_fields(db_path):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    wid = con.execute("SELECT id FROM witness WHERE place IS NULL OR trim(place)='' LIMIT 1").fetchone()[0]
    card = next(c for c in text_corpus.witness_cards(con) if c["ref"]["witness_id"] == wid)
    assert "\nLieu :" not in card["text"]
    assert card["text"].startswith(f"Notice Karolin du témoin {wid}")


def test_cote_number_is_bounded():
    keys = [(m.group(1), m.group(2), m.group(3)) for m in ANY.finditer("Arch. nat., K. 3, n\" 50 ; puis K 3, n° 5.")]
    assert ("K", "3", "50") in keys and ("K", "3", "5") in keys and len(keys) == 2


def test_cote_sub_number_selects_only_its_witness():
    from karolin.kb.edition_links import matches
    w = lambda sub: (f"K-3-12-{sub}", f"K 3, n° 12/{sub}", "K", "3", "12", str(sub))
    table = {("K", "3", "12"): [w(1), w(3)]}
    m = next(ANY.finditer("conservé sous la cote K 3, n° 12/1. La première"))
    assert [x[0][0] for x in matches(m, table)] == ["K-3-12-1"]
    m = next(ANY.finditer("voir K 3, n° 12, au verso"))
    got = matches(m, table)
    assert {x[0][0] for x in got} == {"K-3-12-1", "K-3-12-3"} and all(amb for _, amb in got)
