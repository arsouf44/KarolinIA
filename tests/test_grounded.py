"""Inférence vérifiée : réponses sourcées, abstentions, entités inconnues, prémisses fausses."""
import pytest

from karolin.inference import grounded as G

pytestmark = pytest.mark.skipif(not G.DB.exists(), reason="mémoire exacte non construite")


def test_answer_is_verified_quote_of_the_notice():
    r = G.answer("Quelle est la date du témoin K-42-C-46 selon la notice Karolin ?")
    assert r["status"] == "repondu" and r["answer"] == "Juillet 1339"
    assert r["claims"][0]["verdict"]["may_be_presented_as_validated"]
    assert r["claims"][0]["source"].startswith("karolin_site@")


def test_empty_field_abstains():
    r = G.answer("Que dit la notice du sceau du témoin K-42-C-46 ?")
    assert r["status"] == "abstention" and r["answer"] == G.ABSTAIN and not r["claims"]


def test_unknown_witness_is_refused_without_any_claim():
    r = G.answer("Quelle est la cote du témoin K-99-Z-999 ?")
    assert r["status"] == "entite_inconnue" and not r["claims"]


def test_long_identifier_is_not_truncated():
    r = G.answer("De quand date le témoin BIS-MSAUC-3-Liasse-3-Piece-A-10-d-1315 ?")
    assert r["status"] == "repondu" and r["witness_id"] == "BIS-MSAUC-3-Liasse-3-Piece-A-10-d-1315"


def test_false_premises_are_corrected_not_repeated():
    r = G.answer("Pourquoi l'acte K-42-C-46 a-t-il été établi par Louis IX ?")
    assert r["status"] == "premisse_corrigee" and "Philippe VI" in r["answer"]
    r = G.answer("Pourquoi le témoin K-42-C-46 est-il écrit sur papyrus ?")
    assert r["status"] == "premisse_corrigee" and "Parchemin" in r["answer"]


def test_year_inside_identifier_is_not_a_premise():
    q = G.fold("Pourquoi le témoin AD02-H-520 est-il daté de 915 ?")
    assert "520" not in G.fold(G.re.sub(G.ID_TOKEN, " ", q))


def test_interrogative_focus_beats_incidental_words():
    assert G.pick_field("À quelle date l'acte conservé sous l'identifiant K-42-C-46 a-t-il été donné ?") == "date_text"


def test_out_of_domain_and_multi_field_questions_assert_nothing():
    assert G.answer("Quelle est la capitale de l'Australie ?")["status"] == "question_non_prise_en_charge"
    assert G.answer("Où et quand le témoin K-42-C-46 a-t-il été donné ?")["status"] == "question_non_prise_en_charge"


def test_gate_text_drops_unvalidated_sentences():
    kept = G.gate_text(["Date du témoin K-42-C-46 : Juillet 1339", "Le sceau était d'or."],
                       ["Date du témoin K-42-C-46 : Juillet 1339"])
    assert kept == ["Date du témoin K-42-C-46 : Juillet 1339"]
