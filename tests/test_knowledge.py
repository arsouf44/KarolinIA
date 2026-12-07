"""Connaissance de la littérature : entités, indices de question ouverte, nouveauté, fouille."""
from karolin.knowledge.entities import CUE_RE, NEGATED, OPEN_RE, fold, sovereigns_in, topics_in
from karolin.knowledge.novelty import decompose
from karolin.knowledge.patterns import bh, family, roman_value, year_of
from karolin.knowledge.scan import latin_names, legends_in, norm_legend


def test_sovereign_forms_multilingual_and_unambiguous():
    t = fold("Karl der Kahle et Charles le Chauve ; Ludwig der Deutsche ; Louis VII ; Louis VI.")
    assert sovereigns_in(t) == {"charles2", "louis-germ", "louis7", "louis6"}
    assert sovereigns_in(fold("Charles et Louis, sans épithète")) == set()


def test_cues_by_category_and_negation():
    t = fold("On ignore pourquoi. Il est curieux que le sceau manque. Die Frage bleibt offen.")
    assert CUE_RE["question_ouverte"].search(t) and CUE_RE["anomalie"].search(t)
    s = fold("Ein solcher Vorgang ist an und für sich nicht ungewöhnlich")
    m = OPEN_RE.search(s)
    assert m and NEGATED.search(s[max(0, m.start() - 30):m.start()])


def test_topics():
    assert "sceau" in topics_in(fold("le sceau plaqué")) and "monogramme" in topics_in(fold("Monogramm"))


def test_legends_and_latin_names():
    found = legends_in("Le sceau porte la légende : + KAROLVS GRATIA DEI REX, autour du buste.")
    assert any("KAROLVS" in l for l, _ in found)
    assert "karolus" in latin_names("+ KAROLVS GRATIA DEI REX")
    assert norm_legend("+ KAROLVS GRATIA DEI REX") == "KAROLUS GRATIA DEI REX"


def test_novelty_decomposition():
    els = {(e["kind"], e["key"]) for e in decompose("Le sceau de Charles le Chauve porte une intaille en cristal de roche, 862")}
    assert ("souverain", "charles2") in els and ("notion", "sceau") in els and ("notion", "intaille") in els
    assert ("notion", "cristal") in els and ("annee", "862") in els


def test_roman_and_years():
    assert roman_value("M° C° LXXX° II°") == 1182
    assert year_of("Actum Parisius, anno ab incarnatione Domini M° C° LXXX V.", "") == 1185
    assert year_of("Data", "1188, 1er nov.") == 1188
    assert year_of("Data", "p. 530 de l'édition") is None


def test_bh_and_families():
    q = bh([0.01, 0.04, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in q) and q[0] <= q[3]
    assert family("sceau:conserve") == family("sceau:disparu") and family("inv_trinitas") == "inv_"
