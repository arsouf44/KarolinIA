from karolin.epistemic.verifier import Verifier


def mk(**kw):
    base = {"id": "t", "statement": "s", "kind": "fait_documente", "evidence": []}
    base.update(kw)
    return base


def test_valid_editorial_with_exact_quote(db_path):
    v = Verifier(str(db_path)).verify(mk(kind="information_editoriale", predicate="cite",
                                         statement="Notice K-1-7-1 : « vir inluster Daobercthus »", evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": "vir inluster Daobercthus"}]))
    assert v.validated, v.to_dict()


# ------------------------------------------------------------------ faille de l'audit du 2026-12-07 et V6–V8
def test_audit_attack_invented_statement_with_trivial_quote(db_path):
    """« Louis VII scellait ses diplômes d'une bulle d'or à l'effigie de Charlemagne », preuve « de » : était validé."""
    v = Verifier(str(db_path)).verify(mk(statement="Louis VII scellait ses diplômes d'une bulle d'or à l'effigie de "
                                                   "Charlemagne", evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": "vir"}]))
    assert not v.validated
    assert any(c.code == "V7_binding" and not c.ok for c in v.checks)
    assert any(c.code == "V6_independence" and not c.ok for c in v.checks)


def _k171_text(db_path):
    import sqlite3
    con = sqlite3.connect(db_path)
    r = con.execute("SELECT analysis, title FROM witness WHERE id='K-1-7-1'").fetchone()
    return " ".join(x for x in r if x)


def _sentence(db_path, min_words=6):
    import re
    words = re.sub(r"\s+", " ", _k171_text(db_path)).split(" ")
    return " ".join(words[:max(min_words, 8)])


def test_cite_statement_with_added_claim_rejected(db_path):
    q = _sentence(db_path)
    v = Verifier(str(db_path)).verify(mk(kind="information_editoriale", predicate="cite",
                                         statement=f"Notice K-1-7-1, scellée par Charlemagne en 1215 : « {q} »",
                                         evidence=[{"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
    assert not v.validated


def test_free_statement_anchor_and_number_swaps_rejected(db_path):
    q = _sentence(db_path, 8)
    ok = Verifier(str(db_path)).verify(mk(kind="information_editoriale", statement=q, evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
    assert ok.validated, ok.to_dict()
    for bad in (q + " Charlemagne", q + " en 1215", "Il n'est pas vrai que " + q[0].lower() + q[1:]):
        v = Verifier(str(db_path)).verify(mk(kind="information_editoriale", statement=bad, evidence=[
            {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
        assert not v.validated, bad


def test_documented_fact_needs_two_sources_and_primary(db_path):
    q = _sentence(db_path, 8)
    one = Verifier(str(db_path)).verify(mk(kind="fait_documente", statement=q, evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
    assert not one.validated and any(c.code == "V6_independence" and not c.ok for c in one.checks)


def test_modal_marker_forces_hypothesis(db_path):
    q = _sentence(db_path, 8)
    v = Verifier(str(db_path)).verify(mk(kind="information_editoriale", statement="Probablement : " + q, evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
    assert not v.validated and any(c.code == "V8_type" and not c.ok for c in v.checks)


def test_direct_observation_requires_region(db_path):
    q = _sentence(db_path, 8)
    v = Verifier(str(db_path)).verify(mk(kind="observation_directe", statement=q, evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": q}]))
    assert not v.validated and any(c.code == "V8_type" and not c.ok for c in v.checks)


def test_structured_notice_value_must_equal_field(db_path):
    import sqlite3
    con = sqlite3.connect(db_path)
    place = con.execute("SELECT place FROM witness WHERE id='K-1-7-1'").fetchone()[0]
    if not place:
        import pytest
        pytest.skip("témoin sans lieu")
    good = mk(kind="information_editoriale", subject_type="witness", subject_id="K-1-7-1", predicate="place",
              value=place, statement=f"Lieu du témoin K-1-7-1 : {place}",
              evidence=[{"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": place}])
    assert Verifier(str(db_path)).verify(good).validated
    bad = dict(good, value="Reims", statement="Lieu du témoin K-1-7-1 : Reims",
               evidence=[{"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": place}])
    assert not Verifier(str(db_path)).verify(bad).validated


def test_invented_quote_rejected(db_path):
    v = Verifier(str(db_path)).verify(mk(evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": "texte qui n'existe pas dans la notice"}]))
    assert not v.validated and any(c.code == "V2_quote" and not c.ok for c in v.checks)


def test_invented_reference_rejected(db_path):
    v = Verifier(str(db_path)).verify(mk(evidence=[{"stance": "soutient", "ref_type": "publication", "ref_id": "pub:inexistant"}]))
    assert not v.validated


def test_no_supporting_evidence_not_validated(db_path):
    assert not Verifier(str(db_path)).verify(mk()).validated


def test_chronology_outside_reign_rejected(db_path):
    v = Verifier(str(db_path)).verify(mk(kind="inference", subject_type="witness", subject_id="K-1-7-1",
                                         predicate="annee", value="1100",
                                         evidence=[{"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1"}]))
    assert not v.validated


def test_hypothesis_never_presented_as_validated(db_path):
    v = Verifier(str(db_path)).verify(mk(kind="hypothese", evidence=[{"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1"}]))
    assert v.passed and not v.validated
