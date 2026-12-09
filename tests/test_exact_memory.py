"""Mémoire exacte d'abord : sur les formes « de mémoire », le système répond juste à partir de la base."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "training" / "grounded_sft_v3" / "eval.jsonl"
pytestmark = [pytest.mark.requires_real_db, pytest.mark.skipif(not EVAL.exists(), reason="jeu v3 absent")]

KINDS = ("temoin_par_coeur", "sceau_type", "sceaux_souverain", "temoins_souverain", "legende_litterature",
         "monogramme_litterature", "chancellerie", "date_incarnation", "lecture", "absent", "premisse",
         "citation_litt", "absent_litt")


def test_memory_forms_exact_and_model_error_replaced():
    from karolin.evaluation.gate_bench import _l2_train
    from karolin.inference.exact_memory import system_answer
    l2 = _l2_train()
    l2.ABSTENTIONS[:] = json.loads((EVAL.parent / "MANIFEST.json").read_text())["abstentions"]
    seen = {}
    for line in EVAL.open(encoding="utf-8"):
        it = json.loads(line)
        if it["kind"] in KINDS and seen.get(it["kind"], 0) < 6:
            seen[it["kind"]] = seen.get(it["kind"], 0) + 1
            out = system_answer(it, "réponse inventée (notice Karolin X-0)")     # sortie fausse du modèle
            assert out["par"] != "modele_verifie", it["kind"]
            assert l2.score(it, out["answer"])["ok"], (it["kind"], out["answer"][:120], it["answer"][:120])
    assert set(seen) == set(KINDS)
