from karolin.epistemic.verifier import Verifier


def mk(**kw):
    base = {"id": "t", "statement": "s", "kind": "fait_documente", "evidence": []}
    base.update(kw)
    return base


def test_valid_editorial_with_exact_quote(db_path):
    v = Verifier(str(db_path)).verify(mk(kind="information_editoriale", evidence=[
        {"stance": "soutient", "ref_type": "witness", "ref_id": "K-1-7-1", "quote": "vir inluster Daobercthus"}]))
    assert v.validated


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
