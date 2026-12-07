"""Tableau des compétences du cahier (§22, §22.1) : ce qui est mesuré, sur quoi, avec quelle incertitude.

Le cahier interdit toute promesse de perfection (§22.1) : chaque compétence est soit **mesurée**
(nombre de cas, taux, intervalle de Wilson à 95 %, fichier de résultats), soit **partielle**
(mesure indirecte ou sur un sous-cas), soit **non mesurée**. Rien n'est extrapolé. Le tableau est
recalculé depuis evaluation/results/*.json. Il n'est jamais saisi à la main.

Usage : python -m karolin.evaluation.competences → evaluation/COMPETENCES.md, evaluation/results/competences.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "evaluation" / "results"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def m(k: int, n: int) -> dict:
    return {"k": k, "n": n, "taux": round(k / n, 4) if n else None, "ic95": wilson(k, n)}


def build() -> list[dict]:
    g, l1, e2a = load("grounded_inference.json"), load("l1_text_qlora.json"), load("e2a_adapter_dinov3Hp.json")
    acts, ctx, rel = load("acts_extraction.json"), load("context_classifier_p4.json"), load("relevance.json")
    e2b = load("e2b_lora.json")
    rows = []

    def row(comp, statut, mesure, source, limite):
        rows.append({"competence": comp, "statut": statut, "mesure": mesure, "source": source, "limite": limite})

    if g:
        s = g["sets"]
        b2 = s.get("B2_paraphrases_test", {})
        ok = b2.get("exact", 0) + b2.get("abstention_correcte", 0)
        row("Restitution de connaissances (notices)", "mesuré",
            {"systeme_verifie_B2": m(ok, b2.get("n", 0)), "affirmations_fausses_total": m(g["affirmations_fausses"], g["questions"]),
             "L1_seul_exactitude": l1 and l1["metrics"]["held_out_probes"]["exact_rate"]},
            "grounded_inference.json ; l1_text_qlora.json",
            "Champs des notices seulement ; formulations écrites par l'agent.")
        d = s.get("D_premisses_fausses", {})
        row("Résistance aux informations trompeuses (prémisses fausses)", "mesuré",
            {"premisses_signalees": m(d.get("premisse_signalee", 0), d.get("n", 0)),
             "affirmations_fausses": m(d.get("affirmation_fausse", 0), d.get("n", 0))},
            "grounded_inference.json (jeu D)", "Trois types de prémisse (support, souverain, année) ; pas de prémisse sur la littérature.")
        c = s.get("C_entites_inexistantes", {})
        row("Reconnaître l'incertitude (abstention)", "mesuré",
            {"entites_inventees_refusees": m(c.get("abstention_correcte", 0), c.get("n", 0)),
             "abstentions_correctes_B2": m(b2.get("abstention_correcte", 0), b2.get("abstention_correcte", 0) + b2.get("abstention_a_tort", 0)),
             "L1_seul_abstention": l1 and l1["metrics"]["held_out_probes"]["abstention_rate"]["after"]},
            "grounded_inference.json ; l1_text_qlora.json", "Calibration probabiliste non mesurée (pas de score de confiance continu).")
    if e2a:
        a, f = e2a["adapter"], e2a["frozen"]
        row("Empreintes inédites de matrices / souverains connus (sceaux)", "mesuré",
            {"T1_top1_knn_adaptateur": a["T1_seal_sovereign_top1_knn"], "T1_top1_knn_gele": f["T1_seal_sovereign_top1_knn"],
             "n": a["n"]["T1"], "format": "[valeur, borne basse, borne haute] (bootstrap)"},
            "e2a_adapter_dinov3Hp.json", "Validation croisée groupée par témoin ; pas de protocole par matrice (données de matrice absentes).")
        row("Distinction entre souverains proches", "partiel",
            {"T4_souverain_document_top1": a["T4_doc_sovereign_top1_knn"], "n": a["n"]["T4"]},
            "e2a_adapter_dinov3Hp.json", "Mesure globale ; pas de paires de souverains homonymes ou contemporains isolées.")
        row("Datation (documents)", "mesuré", {"T2_erreur_absolue_moyenne_ans": a["T2_doc_date_mae_years"],
                                               "T2_a_25_ans_pres": a["T2_within_25y"], "n": a["n"]["T2"]},
            "e2a_adapter_dinov3Hp.json", "Datation visuelle globale de la photographie.")
    if e2b:
        row("Vision affinée (LoRA)", "mesuré", {"resultats": e2b.get("results")}, "e2b_lora.json", "Pli 0 seulement.")
    if acts:
        c2 = acts["segmentation_evaluation"]["sample_C_version_2"]
        row("Compréhension des actes (découpage acte par acte)", "partiel", {"bornes_correctes": m(c2["both_ok"], c2["n"])},
            "acts_extraction.json", "Bornes des actes seulement ; parties du discours non évaluées sur échantillon annoté ; lecteur = l'agent.")
    if ctx:
        k, n = ctx["held_out"]["rules_v3_on_C"]
        row("Détection des citations incorrectes ou hors contexte", "mesuré",
            {"contexte_tenu_a_l_ecart_v3": m(k, n), "verificateur_V1_V6": "tests adversariaux (tests/test_verifier*.py)"},
            "context_classifier_p4.json", "Classe « recognition » seulement ; étiquettes de l'agent.")
    if rel:
        t = rel["results"]["test"]
        row("Recherche exhaustive des sources pertinentes", "partiel",
            {"pages_pertinentes_gardees_test": t["relevant_recall"], "n_R": sum(t["confusion"]["R"].values())},
            "relevance.json", "Mesure le filtre de pertinence, pas le rappel d'une recherche documentaire.")
    htr = load("htr_catmus.json")
    if htr:
        t = htr["runs"]["kraken__catmus-medieval-1.6.0.mlmodel@ink__test__cap60"]
        doc = t["by_genre"]["documentaire"]
        row("Lecture des écritures anciennes (HTR)", "mesuré",
            {"CER_test_CATMuS_latin": t["all"]["cer"], "n_lignes": t["all"]["lines"], "CER_chartes": doc["cer"],
             "n_chartes": doc["lines"], "CER_lettres_de_base": t["all"]["cer_base"],
             "moteur": "Kraken + CATMuS Medieval 1.6.0 (TrOCR comparé : CER 0,31–0,41, écarté)"},
            "htr_catmus.json", "Lignes CATMuS latines ≤ XIVe s. tenues à l'écart ; souscriptions en lettres allongées des "
            "actes Karolin non lues (essai interrompu après 3 images, non mesuré) ; pas de transcription en masse des images.")
    for comp, why in [
        ("Identification de matrices inconnues (ensemble ouvert)", "Pas de protocole « souverain inconnu » exécuté."),
        ("Sceaux fragmentaires", "Pas de jeu de fragments annoté."),
        ("Photographies dégradées", "Pas de jeu dégradé contrôlé."),
        ("Traduction de passages complexes", "Aucune traduction produite ni évaluée."),
        ("Qualité des explications historiques", "Dossiers P4, P1 produits ; aucune validation par un spécialiste (non simulée)."),
        ("Hypothèses nouvelles et vérifiables", "Aucune mesure ; pilotes de découverte non évalués."),
        ("Détection de nouveauté", "Aucune mesure."),
    ]:
        row(comp, "non mesuré", None, "—", why)
    return rows


def main() -> None:
    rows = build()
    (RES / "competences.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Compétences du cahier (§22, §22.1) — état mesuré",
             "", "Généré par `python -m karolin.evaluation.competences` depuis `evaluation/results/`. "
             "Intervalles : Wilson 95 % pour les proportions, bootstrap pour les résultats visuels. "
             "Aucune promesse de perfection : une compétence non mesurée est déclarée comme telle.", "",
             "| Compétence | Statut | Mesure | Source | Limite |", "|---|---|---|---|---|"]
    for r in rows:
        mes = "—" if r["mesure"] is None else json.dumps(r["mesure"], ensure_ascii=False).replace("|", "/")
        lines.append(f"| {r['competence']} | {r['statut']} | {mes} | `{r['source']}` | {r['limite']} |")
    (ROOT / "evaluation" / "COMPETENCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['statut']:11s} {r['competence']}")


if __name__ == "__main__":
    main()
