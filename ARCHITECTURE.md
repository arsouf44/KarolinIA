# ARCHITECTURE — KAROLIN UNIVERSALIS

> Statut : **v0 en construction** (relu le 2026-12-07 après l'audit du commanditaire). Ce document distingue ce qui est implémenté et mesuré (✅),
> implémenté mais non encore évalué (🧪) et prévu (📐). Aucune capacité n'est revendiquée sans
> mesure : voir `evaluation/results/` et `PROJECT_STATE.md`.

## 1. Problèmes fondamentaux et réponses architecturales

| # | Problème des IA généralistes pour ce domaine | Réponse architecturale |
|---|---|---|
| P1 | Mémoire paramétrique approximative : un LLM « se souvient » mal d'un acte obscur et invente | **Mémoire exacte** séparée des poids (SQLite + FTS5, JSON brut conservé), interrogeable exhaustivement ✅ |
| P2 | Recherche vectorielle top-k : rappel incomplet, invisible | Recherche **exhaustive structurée** (filtres + lexical sans limite) et compte total toujours renvoyé ✅ |
| P3 | Confusion des statuts épistémiques (notice ≠ observation ≠ hypothèse) | **Espace épistémique** typé : propositions (10 types), preuves orientées, dépendances, groupes d'indépendance ✅ |
| P4 | Hallucination de références et de citations | **Vérificateur déterministe** + barrière de sortie ; aucun LLM dans la boucle de vérification. V1–V6 contrôlaient l'existence et l'exactitude de la citation, **pas qu'elle porte l'énoncé** : l'audit du 2026-12-07 a fait valider un énoncé inventé avec la seule citation « de ». Ajouts du 2026-12-07 : V6 exigeant (2 sources indépendantes pour un fait documenté), V7 liaison énoncé–preuve (valeur structurée égale au champ ; sinon citation ≥ 4 mots, ancres de l'énoncé présentes, 60 % des mots de contenu portés, négation), V8 type contrôlé (fait documenté → source primaire ou édition ; observation directe → région ; marqueur modal → hypothèse). Banc de perturbations : `src/karolin/evaluation/perturbation_bench.py` → `evaluation/results/perturbation_bench.json`. Contrôle d'implication appris (C3) : absent 🧪 |
| P5 | Images UHD réduites à 224 px | **Perception multi-résolution** : niveau global (1024), tuilage géoréférencé (2048, tuiles 512, recouvrement 25 %), coordonnées dans le repère du master 🧪 |
| P6 | Fondations visuelles génériques non adaptées aux sceaux/écritures médiévales | **KAROLIN-Adapter** (E2a) : projection métrique multi-tâche apprise ✅ mesurée ; adaptation partielle LoRA des fondations (E2b) mesurée puis **non retenue** (moins bonne qu'E2a, §3.3) |
| P7 | Fuite d'information (recadrages d'un même acte, photographies partagées) | Groupes d'indépendance par **union-find** sur témoins ↔ photographies ; partitions par groupe ✅ |
| P8 | Classification forcée parmi des classes connues | **Reconnaissance ouverte** : score de similarité maximale ; mesuré en E1 : AUROC 0,69, FPR@95 = 1,0 sur 17 cas inconnus seulement (`evaluation/results/e1_baselines.json`), donc inutilisable ; calibration conforme (E3) 📐 |
| P9 | Description ≠ explication | **Moteur explicatif** `karolin.engine.dossier` : spécification → relevé exhaustif, regroupement par acte, historiographie, tests à critères fixés, hypothèses concurrentes, vérification V1–V6, conclusion déterministe, versions ; outils MCP 🧪 (dossier pilote P4) |
| P10 | Droits hétérogènes | Registre C/S/E/R ; drapeau `trainable` propagé jusqu'aux partitions ✅ |

## 2. Espaces cognitifs (cahier §7) et leur réalisation

| Espace | Réalisation actuelle | Fichiers |
|---|---|---|
| Documentaire | `witness`, `legal_act`, `image`, `image_witness`, `region`, `publication`, `seal_type` | `data/schemas/kb.sql`, `src/karolin/kb/build.py` |
| Relationnel | clés étrangères + `external_link`, `publication_sovereign` ; graphe exportable | idem |
| Temporel | années normalisées, règnes, chronologies exhaustives | `api.chronology` |
| Épistémique | `proposition`, `evidence`, `proposition_dependency` | `src/karolin/epistemic/` |
| Perceptif | plongements globaux + tuiles géoréférencées ; adaptateur | `kaggle/e1_embeddings/`, `src/karolin/vision/` |
| Linguistique | HTR Kraken CATMuS mesuré (CER 3,11 % sur 855 lignes, `evaluation/results/htr_catmus.json`), appliqué à **aucune** image Karolin ; textes d'édition extraits acte par acte (OCR non corrigé) ; 📐 lemmatisation latine, traduction, alignement édition ↔ image | `src/karolin/htr/`, `src/karolin/acts/` |
| Conceptuel / hypothétique | dossiers d'hypothèses (moteur R1) 🧪, hypothèses encore écrites à la main dans les spécifications (le cahier §17.1 demande une enquête autonome : 📐) ; ontologie dérivée du schéma réel (`knowledge/ontology/ontology.json`) ; 📐 ontologie diplomatique fine | `src/karolin/engine/`, `research/dossiers/`, `knowledge/ontology/` |

## 3. Composants appris

### 3.1 Fondations visuelles évaluées (gelées) — E1
| Clé | Modèle (identifiant exact) | Paramètres | Entrée |
|---|---|---|---|
| dinov2L | `timm/vit_large_patch14_dinov2.lvd142m` | ~304 M | aire 518², seaux d'aspect |
| dinov3L | `timm/vit_large_patch16_dinov3.lvd1689m` | ~303 M | aire 512² + tuiles 512 |
| dinov3Hp | `timm/vit_huge_plus_patch16_dinov3.lvd1689m` | ~840 M | aire 512² |
| dinov3_7b | `timm/vit_7b_patch16_dinov3.lvd1689m` | ~6,7 G | aire 256², vues de sceaux ; blocs répartis sur 2 T4 |
| siglip2 | `google/siglip2-so400m-patch14-384` | ~400 M (vision) | 384² avec marges |
| hog | HOG (scikit-image), 256² | — | baseline morphologique classique |

Seaux d'aspect : rapport h/w arrondi au plus proche de {1/3, 1/2, 2/3, 3/4, 1, 4/3, 3/2, 2, 3}
(log-distance) à aire constante, dimensions multiples du pas de patch : les proportions des
documents (papyrus 143 × 33 cm…) sont respectées à quelques pour cent près.

### 3.2 KAROLIN-Adapter v0 (implémenté : `src/karolin/vision/adapter.py`)
Entrée z = [n(f_cls) ; n(f_avg)] (n = normalisation L2 ; concaténation possible de plusieurs fondations).

  g(z) = n( W₂ · GELU(W₁ · LN(z)) + P z ),   s_ij = ⟨g(z_i), g(z_j)⟩ / τ

Soit G(i) le groupe d'indépendance de i, A(i) = { a : G(a) ≠ G(i) }.

- **SupCon groupé** (catégories c : souverain par domaine, type diplomatique) :
  P(i) = { p ∈ A(i) : c_p = c_i },
  L_cat = − Σ_i 1/|P(i)| Σ_{p∈P(i)} log [ exp(s_ip) / Σ_{a∈A(i)} exp(s_ia) ].
  Les paires de même groupe ne sont ni positives ni négatives : le modèle apprend la catégorie
  diplomatique, pas la reconnaissance d'un même parchemin.
- **Contraste temporel doux** (dans chaque domaine) : q_ij ∝ exp(−|y_i − y_j| / σ) sur A(i),
  L_time = Σ_i KL( q_i ‖ softmax_{j∈A(i)} s_ij ), σ = 25 ans.
- **InfoNCE inter-vues** : (sceau ou verso du témoin w) ↔ (recto de w).
- L = λ_sov L_sov + λ_type L_type + λ_time L_time + λ_inst L_inst.

Hypothèse testée (E2a) : à protocole identique (kNN cosinus, mémoire sans le groupe interrogé),
g améliore T1–T5 par rapport à la représentation gelée. Si ce n'est pas le cas, on le déclare.

Résultat ✅ (`evaluation/results/e2a_adapter_dinov3Hp.json`, CV groupée 5 plis, dinov3Hp, IC bootstrap) :
T1 sceau → souverain 0,422 → 0,536 ; T4 document → souverain 0,340 → 0,528 ; T2 datation MAE 34,6 → 20,8 ans ;
T5 détail → recto R@10 0,165 → 0,476 ; T3 type diplomatique 0,718 → 0,730 (gain non significatif). L'exactitude
sceau → souverain reste faible (0,54) ; rien n'existe encore pour les matrices, les légendes ou les monogrammes.

### 3.3 E2b — LoRA sur la fondation : mesurée, non retenue (2026-12-07)
`kaggle/e2b_lora` v2 (T4 ×2, 1,08 h) : LoRA r = 16 sur les 8 derniers blocs de
`vit_huge_plus_patch16_dinov3.lvd1689m`, mêmes pertes qu'E2a, pli 0 tenu à l'écart, 4 époques (arrêt au budget).
Résultats (`evaluation/results/e2b_lora.json`, même pli, kNN) :

| Tâche | Gelé | Adaptateur E2a | LoRA E2b |
|---|---|---|---|
| T1 sceau → souverain (top-1 kNN) | 0,490 | 0,688 | 0,604 |
| T4 document → souverain (top-1 kNN) | 0,313 | 0,554 | 0,408 |
| T2 datation (erreur absolue moyenne, ans) | 40,2 | 26,2 | 29,9 |
| T5 détail → recto (R@1) | 0,070 | 0,249 | 0,055 |

La LoRA bat la base gelée mais pas l'adaptateur E2a, pour un coût bien supérieur : **E2a est conservé**.
Reprise envisagée seulement avec une adaptation auto-supervisée préalable sur les tuiles des masters (📐).

### 3.4 Prévu (📐)
- **Reconnaissance ouverte calibrée (E3)** : prédiction conforme (split conformal) sur la
  non-conformité 1 − max_c sim(x, prototypes_c) → ensembles de souverains à couverture garantie,
  abstention « indéterminé » si l'ensemble est vide ou trop large ; évaluation en retirant un souverain à la fois.
- **Correspondance locale géométrique (E4)** (sceaux, monogrammes) : appariement mutuel des jetons de
  patch + vérification RANSAC/homographie → preuve localisée « même matrice / matrice différente ».
- **HTR / latin** : Kraken CATMuS est mesuré (CER 3,11 %) mais non affiné ; affinage sur des lignes de
  masters alignées aux éditions, modèle propre aux lettres allongées ; latin (lemmatisation, abréviations, traduction).

### 3.5 Composant linguistique L1 (🧪 mesuré, 2026-12-07)
Qwen3-8B en 4 bits (NF4) + LoRA r = 32 sur toutes les projections (87 M paramètres entraînables).
Deux phases sur un seul T4 :
- CPT sur le corpus v0 dans l'ordre de priorité (0,96 M jetons, ≈ 3 % du corpus) ;
- SFT sur les sondes d'entraînement (réponse seule ; abstention « La notice Karolin ne l'indique
  pas. » quand le champ est vide).

Mesures (`evaluation/results/l1_text_qlora.json`), sur des témoins jamais vus en SFT :

| Mesure | Avant | Après | Réponse la plus fréquente du champ |
|---|---|---|---|
| Perplexité (validation) | 9,65 | 7,92 | — |
| Exactitude | 9,6 % | 48,2 % | 32,8 % |
| Abstention | 0 % | 90,7 % | 77,1 % |
| Invention | 100 % | 9,3 % | — |

Le gain de savoir se lit contre la réponse la plus fréquente : +15 points, surtout sur le souverain
et la cote. Les dates ne sont pas restituées (2/57).

Ce composant ne remplace pas la mémoire exacte (P1). Il apprend la langue du domaine et
l'abstention. Il n'est pas encore branché dans l'inférence unifiée. Au débit mesuré (161 jetons/s),
une passe complète du CPT demanderait ≈ 290 h de T4 ; la suite passe par le corpus v1 pondéré
(D-021) et par le TPU.

### 3.6 Composant linguistique L2 (non entraîné)
Noyau `kaggle/l2_train` : Qwen3-8B + LoRA r = 32 réparti sur TPU v5e-8 (KerasHub/JAX), CPT pondéré puis
lecture fidèle (jeu `karolin-grounded-sft-v2`). La mesure de débit `karolin-l2-tpu` est restée 10 h en file
sans jamais tourner (supprimée) ; la soumission `karolin-l2-train` v1 a été **retirée de la file le 2026-12-07
vers 18:40**, avant tout calcul, à cause des défauts relevés par l'audit :
- aucune sauvegarde intermédiaire (le LoRA n'était écrit qu'à la fin) ;
- repli mémoire sans accumulation de gradients (chaque micro-lot devenait un pas d'optimiseur) ;
- taux d'apprentissage constant, sans montée ni décroissance ;
- 78 % de la supervision (25 963 exemples sur 33 163) sur la lecture d'un champ de notice, tâche déjà
  résolue par les règles ;
- invite brute, sans le gabarit de conversation de Qwen3 ;
- effet du CPT non mesuré (ni perplexité de validation ni sondes en livre fermé).

L2 v3 est en préparation (étape 0.4) ; aucun TPU avant un test CPU réussi et des jeux prêts. Service prévu
après entraînement : `karolin.training.l2_export` (LoRA → PEFT), `karolin.inference.int8` (int8, ≈ 9 Go),
`karolin.inference.reader` (lecture sous barrière).

## 4. Interfaces
- **API Python** `src/karolin/api.py` (fonctions pures, JSON) ✅
- **CLI** `python -m karolin.cli …` ✅
- **Serveur MCP** `integration/mcp_server.py` (stdio, <!-- auto:outils -->32 outils<!-- /auto:outils --> ; nombre généré par
  `python -m karolin.docs_sync`) ✅ — testé avec un client MCP réel le 2026-12-06 (13 outils à cette date) ;
  les outils ajoutés depuis sont testés par l'API et la CLI. `verify_proposition` expose le vérificateur à Claude :
  d'où l'importance de V6–V8.

## 5. Ressources d'inférence
La mémoire exacte (~2,3 Go avec le texte intégral de la littérature) et les index de plongements (fp16) tiennent sur un poste ordinaire ;
les fondations sont chargées séquentiellement à la demande ; les représentations du corpus sont
pré-calculées sur Kaggle. Aucun chargement simultané de dizaines de milliards de paramètres n'est
supposé.
