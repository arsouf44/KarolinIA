"""HTR : métriques, normalisation, et capacité jamais simulée quand le moteur manque."""
import importlib.util
import os

import pytest

from karolin.htr.catmus_eval import edit_distance, norm_base, norm_graphematic, score_lines
from karolin.htr import read as htr_read


def test_graphematic_keeps_abbreviations():
    assert norm_graphematic("ꝑpetuũ   successorib") == "ꝑpetuũ successorib"


def test_base_letters_fold_conventions():
    assert norm_base("ꝑpetuũ") == norm_base("ppetuu")
    assert norm_base("Iuſtitiæ, uiuat!") == "iustitiae uiuat"
    assert norm_base("vinea") == norm_base("uinea")


def test_cer_counts_edits():
    assert edit_distance("abc", "abd") == 1
    s = score_lines([{"gt": "abcd", "pred": "abed", "seconds": 0.1}])
    assert s["cer"] == 0.25 and s["lines"] == 1


def test_unavailable_engine_is_declared(monkeypatch, tmp_path):
    if importlib.util.find_spec("kraken"):
        pytest.skip("Kraken installé dans cet interpréteur")
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.delenv("KAROLIN_HTR_PYTHON", raising=False)
    r = htr_read.read_image(img, line=True)
    assert r["available"] is False and "Kraken" in r["reason"]


def test_missing_image():
    r = htr_read.read_image("/nonexistent/image.png")
    assert r["available"] is False
