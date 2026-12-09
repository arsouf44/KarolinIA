"""Questions libres : comprises, puis réponses de la mémoire exacte avec leur source ; noms de règne partagés."""
import pytest

from karolin.training.sft_v3 import DB

pytestmark = pytest.mark.skipif(not DB.exists(), reason="base KAROLIN absente")


def test_understand_and_answer():
    from karolin.inference.free import answer, normalize, sovereigns_in
    assert normalize("Charles 3 le Simple") == "charles iii le simple"
    assert sovereigns_in("le sceau de Charles III le Simple") == ["charles3"]
    assert set(sovereigns_in("le sceau de Charles III")) == {"charles3", "charles-gros"}
    assert sovereigns_in("Carloman II et son monogramme") == ["carloman2"]
    assert sovereigns_in("Louis le Pieux") == ["louis1"]
    r = answer("De mémoire, cite les lectures publiées de la légende sigillaire de Charles III le Simple, avec leurs sources.")
    assert r["comprise"] and len(r["reponses"]) == 1
    assert "KAROLVS GRATIA DI REX" in r["reponses"][0]["reponse"] and "Lot" in r["reponses"][0]["reponse"]
    r = answer("Quelle légende porte le sceau n° 26 de Douët d'Arcq ?")
    assert r["reponses"][0]["reponse"].startswith("« † KAROLVS MISERICORDIA DI IMPERATOR AVG »")
    assert not answer("Qui était le pape en 800 ?")["comprise"]


def test_wrong_model_sources_never_pass():
    """La sortie réelle de L2 (2026-12-09) : bonne légende, sources inventées → rejetée, la mémoire exacte répond."""
    from karolin.inference.free import resolve, understand
    it = understand("légende publiée du sceau de Charles III le Simple")[0]
    raw = ("1. « KAROLVS GRATIA DI REX » (13 actes, ex. act:1c6a1142d1c3) (Marie-Adélaïde Nielen, « Les formes de la "
           "puissance. Roi, prince, souverain. Les rois de France en Occident (987-1328) » (2016), p. 105)")
    r = resolve(it, raw)
    assert r["barriere"]["decision"] != "verifie"
    assert r["par"] == "memoire_exacte" and "Lot" in r["reponse"] and "Nielen" not in r["reponse"]


def test_analysis_question_gets_full_seal_dossier():
    from karolin.inference.free import understand
    q = ("Que nous apprennent les sceaux de Childebert IV — type, effigie, légende, mode d'apposition, originaux "
         "conservés — sur la légitimation du pouvoir royal mérovingien ?")
    kinds = [(it["kind"], it["fact"].get("aspect") or it["fact"].get("field")) for it in understand(q)]
    assert ("sceaux_souverain", None) in kinds and ("legende_litterature", None) in kinds
    assert ("temoins_souverain", "sceau") in kinds and ("temoins_souverain", "best_seal_witness") in kinds
