"""Tests du moteur explicatif (R1) : découpage de clause, souscripteur, grammaire, regroupement, tests."""
import re

import pytest

from karolin.engine import dossier as D

SPEC = {"clause": {"before": 260, "boundary": r"[.:;!?]\s", "max_words": 18}}


def test_clause_stops_at_sentence_boundary():
    t = "Signum Karoli gloriosissimi regis. Gammo notarius ad vicem Gothelmi recognovit. Data XVI kal."
    m = re.search(r"recognovit", t)
    s, e = D.clause_of(t, m.start(), m.end(), SPEC)
    assert t[s:e] == "Gammo notarius ad vicem Gothelmi recognovit"


def test_subscriber_skips_editorial_brackets_and_ego():
    stop = {D.fold(w) for w in ["Ego", "Chrismon"]}
    assert D.subscriber_of("[Chrismon.] Sygobaldus jussus ", stop) == "Sygobaldus"
    assert D.subscriber_of("Ego Halinardus ad vicem Padulfi ", stop) == "Halinardus"
    assert D.subscriber_initial("ordinante domno rege Karolo W. ") == "W."


def test_grammar_rejects_narrative_and_keeps_recognition():
    vocab = tuple(D.fold(w) for w in ["notar", "post", "obit", "magistr", "sui", "iuss", "reg", "ad", "uicem"])
    assert D.grammar_ok(" notarius post obitum magistri sui Wfardi jussione regis ", vocab, 2)
    assert not D.grammar_ok(" vel ejus successorum diebus aliquam pateretur molestiam, ", vocab, 2)
    # préfixe court : « a » ne doit pas valider « auctoritatem »
    assert not D.grammar_ok(" auctoritatem aliquam pateretur ", ("a",), 2)


def test_ocr_long_s_variant():
    assert "jussione" in D.ocr_variant("juJJione Régis")


def test_group_acts_merges_reprints_not_distinct_acts():
    mk = lambda q, after, ed=True: {"source": "publication", "quote": q, "after": after, "edition": ed,
                                    "facets": [], "fields": {"subscriber": q.split()[0]}}
    occ = [mk("Gammo notarius ad vicem Gothelmi recognovit", " Data XVI kal. Maii, indictione V"),
           mk("Gammo notarius ad vicem Gothelmi recognovit", " Data XVI kal. Maii, indictione V, anno"),
           mk("Gammo notarius ad vicem Ludovici recognovit", " Datum III idus Octobris anno XII")]
    D.group_acts(occ, 0.55, set())
    assert occ[0]["act"] == occ[1]["act"] != occ[2]["act"]


def test_cooccurrence_undecidable_on_small_samples():
    pytest.importorskip("scipy")                # test exact de Fisher (extra « knowledge »)
    acts = {f"A{i}": {"act": f"A{i}", "facets": ["death", "royal_order"] if i == 0 else []} for i in range(50)}
    r = D.t_cooccurrence(acts, ["death"], "death", "royal_order")
    assert r["verdict"].startswith("indécidable")
