"""La commande de questions libres reproduit le gabarit d'entraînement de L2 v3."""
import json
from pathlib import Path

from karolin.inference.ask import build_prompt
from karolin.inference.reader import chat

EVAL = Path(__file__).resolve().parents[1] / "data" / "training" / "grounded_sft_v3" / "eval.jsonl"


def test_prompt_matches_training_template():
    import pytest
    if not EVAL.exists():
        pytest.skip("jeu v3 absent")
    seen = set()
    for line in EVAL.open(encoding="utf-8"):
        it = json.loads(line)
        p = it["prompt"]
        if "\n\nQuestion : " not in p or not p.endswith("\nRéponse :"):
            continue
        head, q = p.rsplit("\n\nQuestion : ", 1)
        q = q[: -len("\nRéponse :")]
        if head.startswith("Réponds de mémoire") and "mem" not in seen:
            assert build_prompt(q) == p
            seen.add("mem")
        elif head.startswith("Réponds uniquement") and "\n\nPreuve :\n" in head and "ev" not in seen:
            preuve = head.split("\n\nPreuve :\n", 1)[1]
            assert build_prompt(q, preuve) == p
            seen.add("ev")
    assert seen == {"mem", "ev"}
    assert chat("x").startswith("<|im_start|>user\nx<|im_end|>")
