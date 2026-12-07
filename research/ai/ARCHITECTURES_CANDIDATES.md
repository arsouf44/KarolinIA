# Architectures candidates — comparaison (cahier §6)

Rédigé le 2026-12-07, après l'audit du commanditaire. Le cahier (§6) demande plusieurs architectures
véritablement différentes, leurs principes, des prototypes, une comparaison sur des problèmes réels et une
sélection seulement après démonstration. Ce document dit **ce qui a été prototypé et mesuré, et ce qui ne l'a
pas été**. Chaque chiffre renvoie à son fichier ; deux chiffres ne sont comparés que s'ils viennent du même
protocole.

## 1. Critères (tirés du cahier)

| Critère | Source dans le cahier | Mesure utilisée ici |
|---|---|---|
| Aucune affirmation fausse présentée comme validée | §19 | taux d'invention sur questions sans réponse ; faux validés du banc de perturbations |
| Gain d'un composant adapté sur sa version non adaptée | §25.2 | même tâche, même partition, avant / après |
| Ressources gratuites seulement | §4–5 | quota Kaggle : GPU 6 h/semaine, TPU 20 h/semaine (`registers/COMPUTE_LOG.md`) ; machine de service 15 Go |
| Reproductibilité, rechargement propre | §25 | empreintes SHA-256, test de rechargement |
| Connaissance « par cœur » des actes, sceaux, formules | §2.1 | sondes en livre fermé (L1) ; l'examen par cœur n'existe pas encore |

## 2. Les quatre architectures

### (a) Recherche documentaire + modèle généraliste inchangé (« RAG »)
Principe : retrouver des passages (BM25 ou plongements), les donner à un LLM non adapté, qui rédige.
Mesures disponibles :
- Qwen3-8B de base **sans** recherche, en livre fermé : exactitude 9,6 %, invention 100 % sur les questions sans
  réponse (`evaluation/results/l1_text_qlora.json`, colonne « before »).
- Qwen3-8B de base **avec** la notice en preuve, derrière la barrière de lecture : 8 sorties sur 8 rejetées, dont
  2 inventions sur questions sans réponse (`registers/COMPUTE_LOG.md`, ligne « Service int8 de L2 » ; n = 8,
  indicatif seulement).
Limites : le modèle ne suit pas le format de citation, invente quand la preuve est muette, et ne sait rien du
domaine hors du passage fourni. Le cahier (§25.2) exclut qu'une base vectorielle reliée à un modèle inchangé
constitue à elle seule le modèle demandé.

### (b) Modèle de langue affiné seul (mémoire paramétrique, type L1)
Principe : CPT sur le corpus puis SFT ; le modèle répond de mémoire.
Mesures (`evaluation/results/l1_text_qlora.json`, sondes tenues à l'écart) :
- exactitude 9,6 % → 48,2 % (réponse la plus fréquente du champ : 32,8 %) ;
- invention sur questions sans réponse 100 % → 9,3 % ; abstention 90,7 % (réponse la plus fréquente : 77,1 %) ;
- dates : 2/57 ; bénéficiaire et monogramme : le modèle donne exactement la réponse la plus fréquente
  (44/44 et 47/47 pour les deux) ;
- perplexité de validation 9,65 → 7,92 ;
- rechargement en bf16 : 6/10 réponses identiques, abstention 71,4 % au lieu de 90,7 % (`l1_reload.json`).
Limites : 9,3 % d'invention reste incompatible avec §19 ; le CPT n'a vu que 0,96 M jetons (≈ 3 % du corpus) ;
une passe complète demanderait ≈ 290 h de T4 au débit mesuré (161 jetons/s). Un LoRA apprend peu de
connaissances nouvelles (Biderman et al., 2024, cité dans l'audit).

### (c) Hybride retenu : mémoire exacte + vérificateur déterministe + composants adaptés + lecteur sous barrière
Principe : les faits viennent d'une mémoire exacte (SQLite + FTS5) ; un vérificateur sans modèle génératif
(V1–V8) décide de ce qui sort ; les composants appris servent à percevoir (vision), lire et rédiger, jamais de
source d'un fait.
Mesures :
- inférence vérifiée par règles : 0 affirmation fausse sur 9 911 questions (`evaluation/results/grounded_inference.json`).
  **Portée limitée** : 20 formulations de test × 211 témoins, 10 questions hors domaine, aucune question sans
  identifiant de témoin ; c'est une consultation déterministe, pas l'esprit critique d'un modèle ;
- vérificateur : la faille « une citation quelconque valide un énoncé » (audit du 2026-12-07) est corrigée par
  V6–V8 ; banc de perturbations : `evaluation/results/perturbation_bench.json` (faux validés et taux de faux
  rejets publiés) ;
- vision : adaptateur E2a, gain mesuré (§3 ci-dessous) ;
- lecteur L2 : non entraîné (soumission v1 retirée de la file le 2026-12-07 pour défauts) ; aucune mesure.
Limites : la barrière exige aujourd'hui que la valeur soit dans la preuve mot pour mot ; elle empêche toute
explication rédigée (`gate_text`). Le contrôle d'implication appris (C3) n'existe pas.

### (d) Modèle multimodal de bout en bout (image + texte → réponse)
Principe : un seul réseau lit les photographies UHD, les éditions et la littérature, et répond.
Mesures : **aucune**, non prototypé.
Raisons : pas de budget GPU pour adapter un modèle vision-langage de taille utile (6 h de T4 par semaine) ;
aucune paire image → texte alignée à l'échelle de l'acte (49 actes d'édition seulement sont rattachés à un témoin
Karolin : 7 liens forts et 42 probables, `registers/REQUIREMENTS_MATRIX.md` §8) ; incompatibilité avec §19 si le réseau est la source des faits.

## 3. Options de perception visuelle (toutes mesurées)

Protocole E1 (`evaluation/results/e1_baselines.json`, kNN, 519 sceaux pour T1) — fondations gelées :

| Fondation | T1 sceau → souverain (top-1 kNN) | Ensemble ouvert (AUROC, 17 inconnus) | T2 datation (MAE, ans) |
|---|---|---|---|
| DINOv2-L (cls) | 0,428 | 0,691 | 36,9 |
| DINOv3-H+ (cls) | 0,482 | 0,671 | 35,6 |
| SigLIP2 (cls) | 0,366 | 0,659 | 40,7 |

Protocole E2a (`evaluation/results/e2a_adapter_dinov3Hp.json`, CV groupée 5 plis, DINOv3-H+ cls + moyenne) :

| Tâche | Gelé | Adaptateur E2a |
|---|---|---|
| T1 sceau → souverain | 0,422 | 0,536 |
| T4 document → souverain | 0,340 | 0,528 |
| T2 datation (MAE, ans) | 34,6 | 20,8 |
| T5 détail → recto (R@10) | 0,165 | 0,476 |

Protocole E2b (`evaluation/results/e2b_lora.json`, pli 0 seulement) : T1 gelé 0,490, E2a 0,688, LoRA 0,604 ;
T4 0,313 / 0,554 / 0,408 ; T5 R@1 0,070 / 0,249 / 0,055.

Décision : **E2a retenu**, E2b écarté (plus coûteux, moins bon). L'ensemble ouvert reste inutilisable
(AUROC ≈ 0,67–0,69, FPR@95 = 1,0, sur 17 cas seulement) : la prédiction conforme (E3) est à faire.

## 4. Décision et ce qui la changerait

**Retenu : (c).** C'est la seule architecture qui atteint à la fois un taux de fausses affirmations mesuré nul
sur son périmètre et un gain mesuré de composant adapté (E2a), avec les ressources gratuites. (a) et (b) sont
écartées sur mesure (invention 100 % et 9,3 %). (d) n'est pas mesurée : son rejet repose sur les ressources et
les données, pas sur une expérience.

Ce qui changerait la décision :
- un L2 v3 qui, derrière la barrière, répond juste à des questions que les règles ne traitent pas (questions sans
  identifiant, plusieurs passages, régestes) : il deviendrait le cœur de (c) plutôt qu'un accessoire ;
- un contrôle d'implication appris (C3) qui garde 0 faux validé sur le banc de perturbations avec moins de faux
  rejets que V7 : il permettrait des explications rédigées ;
- un accès à du calcul permettant d'adapter un modèle vision-langage, et des paires image ↔ texte alignées à
  l'échelle de l'acte : (d) redeviendrait testable, en composant de perception sous la même barrière ;
- l'échec de C3 ou de L2 v3 sur leurs bancs : on garde (c) avec les règles seules et on le déclare.

## 5. Ce qui manque encore à cette comparaison (déclaré)
- aucune comparaison mesurée de familles non transformer citées par le cahier (espaces d'état, graphes,
  neuro-symbolique appris) : seule la partie symbolique (mémoire, règles, tests exacts) est prototypée ;
- choix de la base de L2 non mesuré : Qwen3-8B contre 14B, LoRA r = 32 contre r = 128 contre réentraînement
  complet d'un 4B (prévu à temps TPU égal) ;
- comparaison avec un généraliste disposant des mêmes sources (Qwen3-8B de base avec la même recherche, Claude
  dans une session) : à faire sur le futur examen par cœur.
