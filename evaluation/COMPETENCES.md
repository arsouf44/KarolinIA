# Compétences du cahier (§22, §22.1) — état mesuré

Généré par `python -m karolin.evaluation.competences` depuis `evaluation/results/`. Intervalles : Wilson 95 % pour les proportions, bootstrap pour les résultats visuels. Aucune promesse de perfection : une compétence non mesurée est déclarée comme telle.

| Compétence | Statut | Mesure | Source | Limite |
|---|---|---|---|---|
| Restitution de connaissances (notices) | mesuré | {"systeme_verifie_B2": {"k": 4220, "n": 4220, "taux": 1.0, "ic95": [0.9991, 1.0]}, "affirmations_fausses_total": {"k": 0, "n": 9911, "taux": 0.0, "ic95": [0.0, 0.0004]}, "L1_seul_exactitude": {"before": 0.0964, "after": 0.4819, "majority_baseline": 0.3283}} | `grounded_inference.json ; l1_text_qlora.json` | Champs des notices seulement ; formulations écrites par l'agent. |
| Résistance aux informations trompeuses (prémisses fausses) | mesuré | {"premisses_signalees": {"k": 589, "n": 589, "taux": 1.0, "ic95": [0.9935, 1.0]}, "affirmations_fausses": {"k": 0, "n": 589, "taux": 0.0, "ic95": [0.0, 0.0065]}} | `grounded_inference.json (jeu D)` | Trois types de prémisse (support, souverain, année) ; pas de prémisse sur la littérature. |
| Reconnaître l'incertitude (abstention) | mesuré | {"entites_inventees_refusees": {"k": 422, "n": 422, "taux": 1.0, "ic95": [0.991, 1.0]}, "abstentions_correctes_B2": {"k": 1096, "n": 1096, "taux": 1.0, "ic95": [0.9965, 1.0]}, "L1_seul_abstention": 0.9068} | `grounded_inference.json ; l1_text_qlora.json` | Calibration probabiliste non mesurée (pas de score de confiance continu). |
| Empreintes inédites de matrices / souverains connus (sceaux) | mesuré | {"T1_top1_knn_adaptateur": [0.5356, 0.4894, 0.5833], "T1_top1_knn_gele": [0.422, 0.373, 0.4706], "n": 519, "format": "[valeur, borne basse, borne haute] (bootstrap)"} | `e2a_adapter_dinov3Hp.json` | Validation croisée groupée par témoin ; pas de protocole par matrice (données de matrice absentes). |
| Distinction entre souverains proches | partiel | {"T4_souverain_document_top1": [0.5279, 0.502, 0.5552], "n": 1256} | `e2a_adapter_dinov3Hp.json` | Mesure globale ; pas de paires de souverains homonymes ou contemporains isolées. |
| Datation (documents) | mesuré | {"T2_erreur_absolue_moyenne_ans": [20.7727, 18.7824, 23.1372], "T2_a_25_ans_pres": [0.7815, 0.7576, 0.8041], "n": 1355} | `e2a_adapter_dinov3Hp.json` | Datation visuelle globale de la photographie. |
| Compréhension des actes (découpage acte par acte) | partiel | {"bornes_correctes": {"k": 34, "n": 40, "taux": 0.85, "ic95": [0.7093, 0.9294]}} | `acts_extraction.json` | Bornes des actes seulement ; parties du discours non évaluées sur échantillon annoté ; lecteur = l'agent. |
| Détection des citations incorrectes ou hors contexte | mesuré | {"contexte_tenu_a_l_ecart_v3": {"k": 26, "n": 29, "taux": 0.8966, "ic95": [0.7361, 0.9642]}, "verificateur_V1_V6": "tests adversariaux (tests/test_verifier*.py)"} | `context_classifier_p4.json` | Classe « recognition » seulement ; étiquettes de l'agent. |
| Recherche exhaustive des sources pertinentes | partiel | {"pages_pertinentes_gardees_test": 1.0, "n_R": 6} | `relevance.json` | Mesure le filtre de pertinence, pas le rappel d'une recherche documentaire. |
| Identification de matrices inconnues (ensemble ouvert) | non mesuré | — | `—` | Pas de protocole « souverain inconnu » exécuté. |
| Sceaux fragmentaires | non mesuré | — | `—` | Pas de jeu de fragments annoté. |
| Photographies dégradées | non mesuré | — | `—` | Pas de jeu dégradé contrôlé. |
| Lecture des écritures anciennes (HTR) | non mesuré | — | `—` | CATMuS/CREMMA non évalués ; aucune vérité terrain de transcription. |
| Traduction de passages complexes | non mesuré | — | `—` | Aucune traduction produite ni évaluée. |
| Qualité des explications historiques | non mesuré | — | `—` | Dossiers P4, P1 produits ; aucune validation par un spécialiste (non simulée). |
| Hypothèses nouvelles et vérifiables | non mesuré | — | `—` | Aucune mesure ; pilotes de découverte non évalués. |
| Détection de nouveauté | non mesuré | — | `—` | Aucune mesure. |
