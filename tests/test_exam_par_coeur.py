import sqlite3

from karolin.training.exam_par_coeur import questions, score


def test_score_short_and_long():
    assert score("† C.......... X FRANC", "La légende est : + C X FRANC.")
    assert not score("Raoul", "Rodolphe II, roi de Bourgogne")
    exp = "Ego in Christi nomine Dado abba de basileca sancti domni Dioninsio martheris peculiares patroni nostri"
    assert score(exp, exp.replace("domni", "domini"))          # une variante sur 16 mots : ≥ 80 %
    assert not score(exp, "Ego in Christi nomine")


def test_no_question_on_empty_field():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE sovereign (id, name, reign, birth, death, burial, dynasty, provenance)")
    con.execute("CREATE TABLE seal_type (id, num, sovereign_id, person, legend, description, form_dim, years, provenance)")
    con.execute("INSERT INTO sovereign VALUES ('raoul','Raoul','923-936',NULL,'936',NULL,'Robertiens','s')")
    con.execute("INSERT INTO seal_type VALUES ('douet:30',30,'raoul',NULL,'.ƆDVLFVS GRATIA DI REX',NULL,NULL,NULL,'d')")
    qs = {(e, f): a for e, _, f, _, a, _ in questions(con)}
    assert qs[("seal_type:douet:30", "attribution")] == "Raoul"
    assert ("sovereign:raoul", "birth") not in qs and qs[("sovereign:raoul", "death")] == "936"
