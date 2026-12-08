import pytest

from karolin.knowledge import coverage_matrix as cm


def test_matrix_names_every_gap(tmp_path, monkeypatch):
    if not cm.DB.exists():
        pytest.skip("mémoire absente")
    monkeypatch.setattr(cm, "OUT", tmp_path / "m.json")
    d = cm.build()
    assert d["souverains"] == len(d["matrice"]) > 0
    for r in d["matrice"]:
        if not r["types_douet"]:
            assert any("Douët" in g for g in r["lacunes"])
        if r["temoins"] and not r["textes_actes"]:
            assert any("texte d'acte" in g for g in r["lacunes"])
