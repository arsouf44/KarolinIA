# ARCHITECTURE — KAROLIN UNIVERSALIS

> Statut : **v0 en construction**. Ce document distingue ce qui est implémenté et mesuré (✅),
> implémenté mais non encore évalué (🧪) et prévu (📐). Aucune capacité n'est revendiquée sans
> mesure : voir `evaluation/results/` et `PROJECT_STATE.md`.

## 1. Problèmes fondamentaux et réponses architecturales

| # | Problème des IA généralistes pour ce domaine | Réponse architecturale |
|---|---|---|
| P1 | Mémoire paramétrique approximative : un LLM « se souvient » mal d'un acte obscur et invente | **Mémoire exacte** séparée des poids (SQLite + FTS5, JSON brut conservé), interrogeable exhaustivement ✅ |
| P2 | Recherche vectorielle top-k : rappel incomplet, invisible | Recherche **exhaustive structurée** (filtres + lexical sans limite) et compte total toujours renvoyé ✅ |
| P3 | Confusion des statuts épistémiques (notice ≠ observation ≠ hypothèse) | **Espace épistémique** typé : propositions (10 types), preuves orientées, dépendances, groupes d'indépendance ✅ |
| P4 | Hallucination de références et de citations | **Vérificateur déterministe** V1–V6 + barrière de sortie ; aucun LLM dans la boucle de vérification ✅ |
| P5 | Images UHD réduites à 224 px | **Perception multi-résolution** : niveau global (1024), tuilage géoréférencé (2048, tuiles 512, recouvrement 25 %), coordonnées dans le repère du master 🧪 |
| P6 | Fondations visuelles génériques non adaptées aux sceaux/écritures médiévales | **KAROLIN-Adapter** : projection métrique multi-tâche apprise, puis adaptation partielle (LoRA) des fondations 🧪/📐 |
| P7 | Fuite d'information (recadrages d'un même acte, photographies partagées) | Groupes d'indépendance par **union-find** sur témoins ↔ photographies ; partitions par groupe ✅ |
| P8 | Classification forcée parmi des classes connues | **Reconnaissance ouverte** : score de similarité maximale, AUROC connu/inconnu ; calibration conforme 📐 |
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
| Linguistique | 📐 HTR (CATMuS/CREMMA), lemmatisation latine, alignement éditions | — |
| Conceptuel / hypothétique | dossiers d'hypothèses (moteur R1) 🧪 ; 📐 ontologie diplomatique | `src/karolin/engine/`, `research/dossiers/` |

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

### 3.3 Étapes suivantes (📐)
- **E2b** : LoRA sur les derniers blocs de la meilleure fondation, mêmes pertes, entrées pixels
  (sceaux à pleine définition locale, tuiles de documents) — Kaggle T4×2.
- **Reconnaissance ouverte calibrée** : prédiction conforme (split conformal) sur la
  non-conformité 1 − max_c sim(x, prototypes_c) → ensembles de souverains à couverture garantie,
  abstention « indéterminé » si l'ensemble est vide ou trop large.
- **Correspondance locale géométrique** (sceaux, monogrammes) : appariement mutuel des jetons de
  patch + vérification RANSAC/homographie → preuve localisée « même matrice / matrice différente ».
- **HTR / latin** : modèles CATMuS/CREMMA (Kraken) évalués puis affinés ; LLM adapté (QLoRA) au
  latin diplomatique sur éditions légalement entraînables.

### 3.4 Composant linguistique L1 (🧪 mesuré, 2026-12-07)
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

## 4. Interfaces
- **API Python** `src/karolin/api.py` (fonctions pures, JSON) ✅
- **CLI** `python -m karolin.cli …` ✅
- **Serveur MCP** `integration/mcp_server.py` (stdio, 13 outils dont `build_dossier`, `get_dossier`, `list_dossiers`) ✅ — testé avec un client MCP réel (2026-12-06).

## 5. Ressources d'inférence
La mémoire exacte (~2,3 Go avec le texte intégral de la littérature) et les index de plongements (fp16) tiennent sur un poste ordinaire ;
les fondations sont chargées séquentiellement à la demande ; les représentations du corpus sont
pré-calculées sur Kaggle. Aucun chargement simultané de dizaines de milliards de paramètres n'est
supposé.
