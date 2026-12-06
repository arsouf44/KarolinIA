# Protocole d'évaluation (établi avant l'entraînement principal)

Version 0.1 — 2026-12-06. Les partitions sont générées de façon déterministe par
`python -m karolin.evaluation.tasks` et versionnées dans `evaluation/splits/`.

## Règles générales
1. **Unité d'indépendance** : groupe de témoins reliés par une photographie commune (D-006).
   Aucune requête n'est comparée à une référence de son groupe ; les plis de validation croisée
   (5) sont attribués par hachage du groupe.
2. **Droits** : images `restricted_photographer_copyright` jamais dans l'entraînement ni la mémoire
   de référence (requêtes seulement).
3. **Étiquettes** : notices Karolin = information éditoriale. Elles supervisent et servent de
   référence ; les désaccords modèle/notice sont des cas à examiner, pas automatiquement des erreurs.
4. **Incertitude** : IC à 95 % par bootstrap sur les groupes (1 000 tirages). Nombre de cas toujours publié.
5. **Baselines obligatoires** : HOG (morphologique classique), chaque fondation gelée, puis
   adaptations ; même code d'évaluation pour tous (adaptateur = identité pour la baseline).

## Tâches visuelles v0
| Tâche | Définition | Métriques |
|---|---|---|
| T1 sceau → souverain | vues `sceau`/`sceau-revers` ; souverains présents dans ≥ 2 groupes (34 classes, 519 images, 348 témoins) | top-1 (1-NN, 5-NN pondéré), top-5, F1 macro |
| T1o monde ouvert | 13 souverains présents dans un seul groupe = « inconnus » | AUROC du score de similarité max, FPR à 95 % TPR |
| T2 datation | recto, années 400–1500 (1 355 images) | EAM (années), médiane, % à ±25 ans |
| T3 type diplomatique | recto ; types présents dans ≥ 10 groupes (10 classes) | top-1, F1 macro |
| T4 souverain émetteur | recto ; souverains dans ≥ 5 groupes (39 classes) | top-1, F1 macro |
| T5 détail → recto | requête sceau/verso ; galerie = tous les rectos | R@1, R@10, MRR (par vue) |

Protocoles sigillographiques spécifiques : T1 = « empreinte inédite (autre témoin) d'un souverain
connu » ; T1o = « souverain/matrice absent de la mémoire ». Le protocole « matrice » proprement dit
(plusieurs matrices par souverain) exige des étiquettes de matrice : 📐 à constituer à partir de
Douët d'Arcq et de l'examen des empreintes (apprentissage actif).

## Tâches prévues (📐)
Transcription (CER/WER sur lignes alignées), traduction (fidélité juridique/sémantique, grille
experte), recherche exhaustive de sources (rappel sur requêtes de référence), détection de
citations incorrectes (jeu adversarial ; cf. `tests/test_verifier.py`), questions à prémisse
fausse et à réponse inconnue (abstention), qualité des dossiers explicatifs (grille §17.1).

## Absence d'experts humains
Aucune évaluation par des spécialistes humains n'a eu lieu à ce stade ; elle n'est pas simulée.
Des dossiers de référence seront préparés pour une validation indépendante.
