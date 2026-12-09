# Carte du modèle — KAROLIN UNIVERSALIS

État au 2026-12-07, soir, après l'audit du commanditaire (branche `claude/determined-dirac-l2gm82`). Cette carte décrit **ce qui existe et a été mesuré** ;
ce qui n'est pas mesuré est dit tel. Les chiffres viennent des fichiers de `evaluation/results/` (table générée :
`evaluation/COMPETENCES.md`) et des registres (`registers/`).

## 1. Nature du système

KAROLIN UNIVERSALIS n'est pas un réseau unique. C'est un instrument composé de quatre ensembles :

- une **mémoire exacte**, reliée aux sources : `knowledge/karolin.db` (SQLite + FTS5, régénérable) ;
- des **composants appris** (vision, texte) ;
- un **vérificateur déterministe** V1–V8, qui forme la barrière de sortie (V6 exigeant, V7 liaison énoncé–preuve et
  V8 type contrôlé ajoutés le 2026-12-07 : avant, une citation quelconque pouvait valider un énoncé inventé) ;
- des **outils** : API, CLI, serveur MCP de <!-- auto:outils -->29 outils<!-- /auto:outils -->, pour Claude.

**Principe :** les poids d'un modèle ne sont jamais la source d'un fait. Toute affirmation présentée comme validée cite une source de la mémoire et passe le vérificateur. Voir `ARCHITECTURE.md`, D-022.

Domaine : actes royaux, sceaux, monogrammes, paléographie et chancelleries, des Mérovingiens à 1364.

## 2. Composants appris

| Composant | Base préentraînée (identifiant exact) | Adaptation | État | Gain mesuré (même protocole, avant → après) | Où |
|---|---|---|---|---|---|
| **E2a KAROLIN-Adapter** (vision) | DINOv3 ViT-H+/16, `vit_huge_plus_patch16_dinov3.lvd1689m` (timm), gelée | projection multitâche (souverain, type, date, instance) sur plongements CLS+moyenne | **validé** (CV groupée par témoin, 5 plis) | sceau → souverain top-1 0,42 → 0,54 ; souverain du document 0,34 → 0,53 ; datation MAE 34,6 → 20,8 ans ; détail → recto R@10 0,17 → 0,48 (IC bootstrap disjoints) | `models/karolin_adapter_v0.pt` (17,9 Mo, non versionné ; SHA-256 au manifeste) |
| E2b LoRA vision | même base | LoRA sur les derniers blocs | mesuré, **non retenu** | meilleur que la base gelée, moins bon qu'E2a (document −14,6 pts, détail → recto R@1 −19,5) | `models/e2b_lora_v2/` (non versionné) |
| **L1** texte | Qwen3-8B (Kaggle Models `qwen-lm/qwen-3/transformers/8b/1`), NF4 | QLoRA r = 32 sur 7 projections, CPT (0,96 M jetons) + SFT | **mesuré**, mesure de référence | sondes tenues à l'écart : exactitude 9,6 % → 48,2 % (réponse la plus fréquente : 32,8 %), invention 100 % → 9,3 % ; perplexité 9,65 → 7,92 | jeu Kaggle privé `arsenegomez/karolin-l1-adapter-v1` ; non branché dans l'inférence |
| **L2** texte | Qwen3-8B (mêmes poids, KerasHub/JAX) | LoRA r = 32 réparti sur TPU v5e-8 : CPT pondéré (corpus v1 nettoyé au chargement) + lecture fidèle v2 (33 163 exemples : notices + citation de la littérature, audités sans erreur, D-026) | **non entraîné** : soumission v1 retirée de la file le 2026-12-07 vers 18:40, avant tout calcul, pour les défauts relevés par l'audit (pas de sauvegarde intermédiaire, pas d'accumulation de gradients, taux d'apprentissage constant, 78 % de la supervision sur une tâche déjà résolue par les règles, invite sans gabarit Qwen3, effet du CPT non mesuré) ; v3 en préparation | — | `kaggle/l2_train` ; voir § 5 pour le service |
| Filtre des questions ouvertes | `intfloat/multilingual-e5-base` (gelé) | régression logistique (C = 30, seuil 0,6) | validé | précision 0,55 [0,40–0,69] (relevé brut) → 0,74 [0,54–0,88], rappel 0,77, sur 40 extraits de test | `src/karolin/knowledge/oq_filter.py` ; `evaluation/knowledge/open_questions_filter.json` |
| Index sémantique de la littérature | `intfloat/multilingual-e5-base` | aucune (index) | en calcul (2 noyaux CPU Kaggle) | — | `karolin.knowledge.semantic` |

**Composant préentraîné non adapté :** HTR, Kraken avec le modèle CATMuS Medieval 1.6.0. Sur 855 lignes CATMuS latines ≤ XIVe s. tenues à l'écart : CER 3,11 %, et 3,78 % sur les chartes. TrOCR (quatre modèles) a été comparé sur les mêmes lignes : CER de 0,31 à 0,41, il est écarté.

## 3. Composants déterministes mesurés

- **Inférence vérifiée** (`karolin.inference.grounded`, outil `answer_question`) :
  - 0 affirmation fausse sur 9 911 questions ;
  - test B2, jamais utilisé pour régler : 4 220/4 220 réponses correctes ;
  - 422 témoins inventés refusés ;
  - 589 prémisses fausses corrigées.
  - Portée : les champs des notices. **Ce banc surestime sa portée** : B2 croise 20 formulations et 211 témoins,
    si bien que la diversité réelle des formulations est de 20, pas de 4 220 ; le jeu hors domaine ne compte que
    10 questions ; une question sans identifiant de témoin (« Qui était le chancelier de Charles le Chauve en
    870 ? ») n'est pas prise en charge. Il mesure une consultation déterministe de la base, pas l'esprit critique
    d'un modèle.
- **Extraction des actes d'édition :**
  - 2 668 actes, issus de 50 éditions ;
  - bornes correctes 34/40 sur échantillon tenu à l'écart ;
  - version 3 : 11/15 sur les nouveaux actes.
- **Contrôle de contexte** (citation éditoriale contre formule) : 26/29 sur échantillon tenu à l'écart.
- **Années des actes :** 19/19 justes sur un tirage tenu à l'écart.
- **Émetteurs homonymes départagés :** 271/273.

## 4. Outils pour l'étude (D-025 : produire des hypothèses nouvelles)

- `test_hypothesis` et `list_traits` : mettre une hypothèse à l'épreuve sur les actes, les témoins ou les 96 types de sceaux. Le test est exact (Fisher), les exceptions sont nommées, l'écart détectable est déclaré.
- `novelty_check` : retrouver les formulations antérieures dans toute la littérature lue. Le verdict est toujours relatif au corpus lu, jamais « inédit » absolu.
- `open_questions`, `seal_legends`, `monogram_passages`, `sovereign_atlas`, `pattern_candidates`, `first_attestations`.

**Limite mesurée :** la fouille v2 a produit 237 candidats. Huit n'ont pas été trouvés dans le corpus lu ; après lecture, ils sont connus de la diplomatique ottonienne. Aucun inédit n'a donc été démontré à ce jour.

## 5. Service du modèle de langue (L2) sur une machine modeste

`karolin.inference.int8` fusionne le LoRA dans les poids et quantifie chaque projection en int8 par ligne. Il utilise PyTorch seul, sans paquet natif.

Mesures sur Qwen3-8B de base, dans un conteneur de 15 Go et 4 cœurs :

| Mesure | Valeur |
|---|---|
| Taille sur disque | 8,8 Go |
| Construction, fragment par fragment depuis Hugging Face | 111 s |
| Chargement | ~ 7 s |
| Mémoire maximale | 9,9 Go |
| Temps par réponse | ~ 22 s |

Contrôle sur Qwen3-0.6B + LoRA de test : 23/24 réponses gloutonnes identiques au bf16.

`karolin.inference.reader` (outil `ask_model`) donne au modèle la notice tirée de la mémoire, avec l'invite de l'entraînement. Il ne laisse sortir que :

- une valeur retrouvée mot pour mot dans la preuve montrée, avec renvoi au bon témoin, puis contrôlée par le vérificateur (V1–V8) ;
- une abstention ;
- un refus justifié ;
- une correction de prémisse conforme.

`read_literature` (outil `ask_model_literature`) fait de même pour la littérature : passages retrouvés par BM25, mis en forme comme à l'entraînement ; ne sort qu'une citation retrouvée mot pour mot dans le passage désigné, avec sa référence et sa page imprimée.

Sur le 8B de base non entraîné, 8 sorties sur 8 ont été rejetées, dont 2 inventions. La mesure avec L2 se fera après l'entraînement (`kaggle/l2_reload`, puis `python -m karolin.inference.reader --eval 64`).

## 6. Usage prévu et usage exclu

**Usage prévu :** instrument de recherche pour une étude menée par un historien, avec Claude. Il sert à :

- interroger la mémoire exacte ;
- retrouver les passages de la littérature ;
- confronter une hypothèse aux données ;
- vérifier qu'une idée n'a pas déjà été formulée ;
- comparer des images du corpus.

**Usage exclu :**

- attribution ou authentification d'une pièce sans examen d'un spécialiste ;
- toute réponse présentée comme validée sans passage par le vérificateur ;
- identification d'une image nouvelle hors corpus (non mesurée).

## 7. Données

- **Sources de la mémoire exacte :**
  - site Karolin (instantané du 2026-12-06) : 2 443 témoins, 96 types de sceaux, 139 souverains ;
  - images (bucket R2, lecture seule) ;
  - littérature : 2 045 publications en texte, 240 479 pages (requête sur `literature_page`, base du 2026-12-07) ;
  - éditions de sources du domaine public : 55 volumes ;
  - dépôts du commanditaire.
- **Accès et droits :**
  - les refus d'accès (robots.txt, CORE, Gallica) sont respectés ;
  - les pages HAL mises en quarantaine (D-013) sont absentes de la base ;
  - le commanditaire déclare détenir les autorisations d'entraînement des auteurs ;
  - aucun texte de la littérature n'est redistribué : `data/` est hors dépôt, et les citations ne dépassent pas 300 caractères.
- **Partitions :**
  - entraînement et évaluation sont séparés par publication, avec quasi-doublons groupés (D14) ;
  - les témoins des sondes sont tenus à l'écart de toute supervision.

## 8. Calcul consommé (`registers/COMPUTE_LOG.md`)

- **GPU Kaggle :** 4,55 h sur 6 h hebdomadaires (E1, L1, E2b).
- **TPU :** 0 h consommée ; 20 h disponibles, renouvellement le 2026-12-12.
- **Autres calculs :** conteneur et noyaux Kaggle CPU, sans quota.

## 9. Récupérer et charger

```bash
git clone … && cd KarolinIA && export PYTHONPATH=src
python3 -m karolin.kb.build                       # mémoire exacte (déterministe)
python3 -m pytest -q tests                        # suite de tests (nombre ci-dessous)
PYTHONPATH=src python integration/mcp_server.py   # serveur MCP
KAROLIN_L2_DIR=<dossier l2_int8> python -m karolin.inference.reader "Où l'acte K-1-7-2 a-t-il été donné ?"
```

Suite : <!-- auto:tests -->155 tests<!-- /auto:tests --> ; serveur : <!-- auto:outils -->29 outils<!-- /auto:outils --> (nombres générés par
`python -m karolin.docs_sync`).

Les poids non versionnés, leurs SHA-256 et la commande qui les a produits sont listés dans `registers/ARTIFACTS_MANIFEST.md` et `deployment/ARTIFACTS.md`. Rien n'est publié sur Hugging Face.

## 10. Limites principales

- L2 n'est pas entraîné. La file d'attente TPU de Kaggle n'est pas le seul obstacle : l'audit du 2026-12-07 a relevé
  des défauts du noyau (sauvegarde, accumulation de gradients, taux d'apprentissage, supervision, gabarit, mesure
  du CPT), corrigés avant toute relance.
- Le vérificateur ne contrôle l'implication citation → énoncé que par règles (V7) ; le contrôle appris est à
  construire.
- L1 n'a vu qu'environ 3 % du corpus.
- Les textes latins des actes sont extraits par OCR non corrigé, sans variantes ni traduction.
- Les souscriptions en lettres allongées ne sont pas lues.
- Non mesurés :
  - sceaux fragmentaires ;
  - photographies dégradées ;
  - ensemble ouvert ;
  - qualité des explications historiques (aucune validation par un spécialiste, et aucune simulée).
- Les étiquettes d'évaluation ont été posées par l'agent, pas par un spécialiste.
- Audit complet, exigence par exigence : `registers/REQUIREMENTS_MATRIX.md`.
