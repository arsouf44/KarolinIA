"""Barrière universelle v3 : aucune erreur porteuse ne sort, les détails accessoires passent signalés."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "training" / "grounded_sft_v3" / "eval.jsonl"

pytestmark = [pytest.mark.requires_real_db,
              pytest.mark.skipif(not EVAL.exists(), reason="jeu v3 absent")]


def _first(kind, pred=lambda r: True):
    for line in EVAL.open(encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] == kind and pred(r):
            return r
    pytest.skip(f"aucune question {kind}")


def test_witness_field_right_wrong_and_other_notice():
    from karolin.inference.fact_gate import gate_item
    r = _first("temoin_par_coeur", lambda r: not r["unanswerable"])
    assert gate_item(r, r["answer"])["decision"] == "verifie"
    wid = r["fact"]["id"]
    assert gate_item(r, f"valeur inventée (notice Karolin {wid})")["decision"] == "rejete"
    assert gate_item(r, r["answer"].replace(wid, "AUTRE-TEMOIN-1"))["decision"] == "rejete"
    assert gate_item(r, "Je ne le sais pas : rien.")["decision"] == "abstention"


def test_unanswerable_only_abstention_passes():
    from karolin.inference.fact_gate import gate_item
    r = _first("sceaux_souverain", lambda r: r["unanswerable"])
    assert gate_item(r, r["answer"])["decision"] == "abstention"
    assert gate_item(r, "1 type chez Douët d'Arcq — n° 1 (800) : « KAROLVS REX ».")["decision"] == "rejete"


def test_incarnation_year_off_by_one_is_rejected():
    from karolin.inference.fact_gate import gate_item
    r = _first("date_incarnation", lambda r: not r["unanswerable"])
    assert gate_item(r, r["answer"])["decision"] == "verifie"
    assert gate_item(r, str(int(r["answer"]) + 1))["decision"] == "rejete"


def test_seal_page_is_accessory_number_is_carrying():
    import re
    from karolin.inference.fact_gate import gate_item
    r = _first("sceau_type", lambda r: re.search(r", p\. \d+\)$", r["answer"]) is not None)
    m = re.search(r", p\. (\d+)\)$", r["answer"])
    g = gate_item(r, r["answer"][:m.start()] + f", p. {int(m.group(1)) + 3})")
    assert g["decision"] == "verifie" and g["signalements"]
    g2 = gate_item(r, re.sub(r"n° [^,)]+", "n° 99999", r["answer"], count=1))
    assert g2["decision"] == "rejete"


def test_false_implication_rejected_by_v7():
    from karolin.inference.fact_gate import gate_item
    r = _first("implication", lambda r: r["answer"].startswith("N'IMPLIQUE"))
    assert gate_item(r, "IMPLIQUE")["decision"] == "rejete"
    assert gate_item(r, "N'IMPLIQUE PAS : x")["decision"] == "abstention"


def test_bench_zero_leak_zero_false_reject():
    from karolin.evaluation.gate_bench import run
    res = run(1364)
    assert res["erreurs_porteuses_passees"] == 0, res["fuites"][:3]
    assert res["faux_rejets_de_reponses_justes"] == 0, res["faux_rejets"][:3]
    assert res["total"]["accessoires_passes_signales"] == res["total"]["accessoires"]
