"""L'audit des jeux de L2 détecte chaque défaut qu'on y injecte (test par mutation), sans faux positif."""
import json

import pytest

from karolin.training.audit import audit_sft, clean_text, parse_passages
from karolin.training.grounded_sft import LIT_ABSENT_TERM, prompt

PASS = ("[1] Giry, Manuel de diplomatique (1894), p. 712\nLe monogramme du roi est tracé par le chancelier.\n"
        "[2] Prou, Recueil des actes de Philippe Ier (1908), p. 281\nLa souscription du chancelier est d'une autre main.")


def lit(kind, answer, target, split="train", pubs=("pub:a", "pub:b"), i=0):
    return {"id": f"glit:{split}:{i}", "split": split, "field": None, "publications": list(pubs), "kind": kind,
            "target": target, "answer": answer, "prompt": prompt(PASS, "Question ?")}


def write(tmp_path, train, ev=()):
    for name, rows in (("train", train), ("eval", ev)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return audit_sft(tmp_path, 512, 120, None)


def test_parse_passages():
    ps = parse_passages(PASS)
    assert ps[2]["page"] == "281" and ps[1]["ref"] == "Giry, Manuel de diplomatique (1894)"


def test_clean_text():
    assert clean_text("Enseigne- ments  de  saint-Louis") == "Enseignements de saint-Louis"
    assert clean_text("Saint-Denis") == "Saint-Denis"


GOOD = [
    lit("citation_litt", "[2] Prou, Recueil des actes de Philippe Ier (1908), p. 281", "souscription du chancelier est", i=0),
    lit("extrait_litt", "« Le monogramme du roi est tracé par le chancelier. » ([1] Giry, Manuel de diplomatique (1894), p. 712)",
        "monogramme", i=1),
    lit("absent_litt", LIT_ABSENT_TERM, "sceptre", i=2),
]


def test_clean_set_has_no_error(tmp_path):
    assert write(tmp_path, GOOD)["n_erreurs"] == 0


@pytest.mark.parametrize("bad,code", [
    (lit("citation_litt", "[2] Prou, Recueil des actes de Philippe Ier (1908), p. 282", "souscription du chancelier est"),
     "citation_incoherente"),                                  # page fausse
    (lit("citation_litt", "[1] Giry, Manuel de diplomatique (1894), p. 712", "souscription du chancelier est"),
     "citation_incoherente"),                                  # mauvais passage
    (lit("extrait_litt", "« Le monogramme du roi est tracé. » ([1] Giry, Manuel de diplomatique (1894), p. 712)",
         "monogramme"), "extrait_incoherent"),                 # citation non littérale
    (lit("extrait_litt", "« Le monogramme du roi est tracé par le chancelier. » ([1] Giry, Manuel de diplomatique (1894), "
                         "p. 712)", "chancelier"), "extrait_ambigu"),   # terme présent deux fois
    (lit("absent_litt", LIT_ABSENT_TERM, "monogramme"), "abstention_litt_incoherente"),  # terme pourtant présent
])
def test_each_defect_is_caught(tmp_path, bad, code):
    res = write(tmp_path, GOOD + [dict(bad, id="glit:train:99")])
    assert code in res["erreurs"], res["erreurs"]


def test_duplicate_and_publication_leak(tmp_path):
    res = write(tmp_path, GOOD + [dict(GOOD[0], id="glit:train:98")],
                [dict(GOOD[2], id="glit:eval:0", split="eval", pubs=["pub:b", "pub:c"], publications=["pub:b", "pub:c"])])
    assert "doublon_exact" in res["erreurs"]
    assert "fuite_publication_entre_partitions" in res["erreurs"]
