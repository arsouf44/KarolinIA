# PROGRAMME SCIENTIFIQUE

Le cahier (`docs/CAHIER_DES_CHARGES.md`) fixe l'ambition ; ce plan fixe l'ordre des preuves à
apporter. Principe : chaque capacité revendiquée = un composant + une tâche d'évaluation + une
mesure contre baseline, sur données sans fuite.

## Axe 1 — Perception (sceaux, monogrammes, écritures, mise en page)
1. Mesurer les fondations gelées (E1) : DINOv2-L, DINOv3-L/H+/7B, SigLIP2, HOG. — *fait en partie* : dinov2L,
   dinov3Hp, siglip2 mesurés (`evaluation/results/e1_baselines.json`) ; dinov3L et 7B non terminés.
2. Apprendre une géométrie diplomatique (E2a) : KAROLIN-Adapter (SupCon groupé, contraste temporel, inter-vues).
   — *fait, retenu* (`evaluation/results/e2a_adapter_dinov3Hp.json`).
3. Adapter les fondations (E2b, LoRA) et comparer à E2a. — *fait, non retenu* : moins bon qu'E2a
   (`evaluation/results/e2b_lora.json`).
4. Preuves localisées (E4) : appariement de jetons + vérification géométrique (même matrice ?).
5. Reconnaissance ouverte calibrée (E3) : prédiction conforme, abstention mesurée.
6. Constitution d'étiquettes de matrices (apprentissage actif) à partir de Douët d'Arcq et des empreintes.

## Axe 2 — Texte (transcription, latin, formulaire)
1. Inventaire des transcriptions accessibles (Karolin `tr`, CARo, MGH DD, Tardif, Chartes et diplômes).
2. Alignement ligne ↔ image ; HTR CATMuS/CREMMA évalué (CER) puis affiné. — *évalué* (Kraken CATMuS, CER 3,11 %,
   `evaluation/results/htr_catmus.json`) ; non affiné ; appliqué à aucune image Karolin.
3. Segmentation diplomatique (invocation … datation) : étiqueteur entraîné sur éditions.
4. Latin diplomatique : LLM ouvert adapté (QLoRA) sur corpus légalement entraînables ; évaluation juridique/sémantique.

## Axe 3 — Littérature et historiographie
1. Acquisition légale (HAL : licences via API ; Persée : conditions d'utilisation ; Internet Archive : domaine public).
2. Registre de couverture : localisé / acquis / lu intégralement / analysé / vérifié / inaccessible.
3. Segmentation des arguments, citations, sources primaires ; graphe de citations ; détection des
   affirmations répétées sans source originale.

## Axe 4 — Raisonnement explicatif et vérification
1. Schéma du dossier explicatif (§17.1) dans l'espace épistémique.
2. Premier dossier pilote : formules de recognition mentionnant décès/remplacement/jussio (P4) —
   instruction exhaustive sur les transcriptions disponibles.
3. Dossiers P1–P3, P5 (sceaux à iconographie apparemment féminine, Thierry III / Childebert III,
   achèvement des monogrammes, matrices/titulature/monnaies).
4. Évaluations adversariales (références inventées, prémisses fausses, citations détournées). — banc de
   perturbations du vérificateur (`src/karolin/evaluation/perturbation_bench.py`, 2026-12-07).

## Comparaison des architectures (cahier §6)
Voir `research/ai/ARCHITECTURES_CANDIDATES.md` : quatre architectures candidates, critères du cahier,
mesures disponibles et ce qui changerait la décision.

## Budget de calcul (Kaggle, quota réel mesuré par l'API le 2026-12-06 : GPU 6 h/semaine, TPU 20 h/semaine)
Le GPU est la ressource la plus rare : il ne sert qu'au calcul lourd sur données déjà prêtes
(règle 8 d'AGENTS.md, D-010). Le TPU (20 h) est la réserve principale pour l'entraînement une fois
le code validé sur CPU (JAX/PyTorch-XLA). Décisions fondées sur la qualité obtenue par heure de
calcul (`registers/COMPUTE_LOG.md`).
