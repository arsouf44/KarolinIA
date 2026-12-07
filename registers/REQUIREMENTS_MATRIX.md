# Matrice exigences → implémentation → état réel → preuves → lacunes

Audit du 2026-12-06 (soir), fait sur les artefacts et non sur les registres ; **mis à jour le 2026-12-07 (soir)**
après l'audit du commanditaire (faille du vérificateur, défauts de L2, registres contradictoires) : comptes relus dans
`knowledge/karolin.db`, fichiers hachés, statuts Kaggle et dépôts Hugging Face interrogés par API.
Référence : `docs/CAHIER_DES_CHARGES.md` (CDC), qui fait foi.

Légende de l'état réel :
- ✅ **vérifié** : preuve reproductible (test, mesure, fichier haché) ;
- 🧪 **partiel** : implémenté et exécuté, mais couverture ou validation insuffisante ;
- ⏳ **soumis, sans résultat** : configuré ou lancé, rien de mesuré ; ne compte pas comme fait ;
- ❌ **absent**.

## Constat global (sans complaisance)

KAROLIN UNIVERSALIS est aujourd'hui :
- une **mémoire exacte** solide (actes du site, sceaux, littérature en texte intégral paginé) ;
- un **vérificateur** déterministe ;
- un **moteur de dossiers explicatifs** en phase pilote ;
- **un seul composant appris retenu dont le gain est mesuré** : l'adaptateur visuel E2a, des poids de
  17,9 Mo ;
- deux composants mesurés mais non retenus ou de portée limitée : L1 (Qwen3-8B QLoRA, CPT sur ≈ 3 % du
  corpus, `evaluation/results/l1_text_qlora.json`) et E2b (LoRA vision, moins bonne qu'E2a,
  `evaluation/results/e2b_lora.json`).

L2 (texte, TPU) **n'est pas entraîné** : la mesure de débit `karolin-l2-tpu` est restée 10 h en file sans
tourner (supprimée) ; la soumission `karolin-l2-train` v1 a été retirée de la file le 2026-12-07 vers 18:40,
avant tout calcul, pour les défauts relevés par l'audit (pas de sauvegarde intermédiaire, pas d'accumulation
de gradients, taux d'apprentissage constant, 78 % de supervision sur une tâche déjà résolue par les règles,
invite sans gabarit de conversation Qwen3, effet du CPT non mesuré). L2 v3 est en préparation.

Faille critique trouvée par l'audit et corrigée le 2026-12-07 : le vérificateur V1–V6 contrôlait qu'une
citation existe, jamais qu'elle prouve l'énoncé (un énoncé inventé sur Louis VII et Charlemagne, de type
`fait_documente`, était « validé » avec la seule citation « de »). V6 exigeant, V7 (liaison énoncé–preuve) et
V8 (type contrôlé) ont été ajoutés ; banc de perturbations `evaluation/results/perturbation_bench.json`.

Restent absents :
- les textes intégraux des actes : **extraits acte par acte depuis 50 éditions (2 668 actes en version 3, D-020)**, mais l'OCR n'est pas corrigé, l'alignement sur les témoins est faible (42 liens probables + 7 forts) et il n'y a ni variantes ni traduction ;
- l'HTR, la traduction, les monogrammes ;
- l'appariement local de matrices et la reconstitution ;
- tout entraînement TPU réellement exécuté (noyau JAX/KerasHub écrit et testé sur CPU, jamais lancé).

Le modèle n'est donc **pas** encore l'intelligence spécialisée exigée par le §1–2 du CDC. Ce
registre fixe l'écart, poste par poste.

## Contradictions trouvées dans les registres (corrigées dans ce commit)

| Où | Contradiction | Réalité vérifiée | Correction |
|---|---|---|---|
| PROJECT_STATE « Limites » | « moteur explicatif (R1) non construit » | `karolin.engine.dossier` existe ; le dossier P4 v1 est vérifié | ligne réécrite |
| PROJECT_STATE « Environnement » | mémoire « ~1,7 Go, ~40 s » | 2,26 Go ; reconstruction en ~55 s | corrigé |
| PROJECT_STATE « État réel » | « 4 885 notices (3 677 uniques) » | table `publication` : 5 239 lignes (1 867 avec texte) | corrigé |
| TASKS E1e | « à faire » | `evaluation/results/e1_baselines.json` existe : T1–T5, kNN et sonde linéaire, IC bootstrap, 3 fondations × 2 regroupements | statut « exécutée » |
| COMPUTE_LOG | soumission E2b absente | `arsenegomez/karolin-e2b-lora` soumis, QUEUED | ligne ajoutée |
| ARTIFACTS_MANIFEST | 3 lignes ; aucun modèle, corpus ni dossier | adaptateur, corpus v0, quasi-doublons, dossiers, baselines | manifeste complété avec SHA-256 |
| deployment/ARTIFACTS.md | « publication HF privée prévue » | API HF : **0 modèle, 0 jeu** sous `arsenegomez` | la lacune est déclarée ; le livrable §25 n'est pas commencé |
| TASKS L1 / E2b | « en cours » | QUEUED, aucun calcul consommé ; L1 soumis à 19:34, E2b à 19:53, toujours en file à 20:46 UTC | précisé « soumis, en file, aucun résultat » |
| ARCHITECTURE §4, cette matrice §23, PROJECT_STATE, carte du modèle, README d'intégration (2026-12-07) | 13, 17, 27, 28 ou 29 outils MCP ; 67, 119 ou 136 tests | <!-- auto:outils -->29 outils<!-- /auto:outils -->, <!-- auto:tests -->147 tests<!-- /auto:tests --> | nombres générés par `python -m karolin.docs_sync` (vérifiés par `tests/test_docs_sync.py`) |
| Cette matrice (2026-12-07) | L1 et E2b « en file d'attente » | L1 mesuré (`l1_text_qlora.json`, rechargement `l1_reload.json`) ; E2b v2 mesuré puis écarté (`e2b_lora.json`) | constat global et §20–21 corrigés |
| ARCHITECTURE §3.3 | E2b présenté comme prévu | mesuré, non retenu | §3.3 réécrit avec les mesures |
| Registres (2026-12-07 après-midi) | « L2 prêt » | soumission v1 retirée de la file pour défauts ; v3 en préparation | constat global, §20–21, §25 corrigés |
| Littérature « priorité 3 » | présentée comme littérature d'appoint | = **tous les volumes IA**, soit 65,5 % des jetons d'entraînement v0. On y trouve les éditions majeures (Bouquet, MGH DD, Sickel) **et** des volumes périphériques (inventaire Clairambault, mélanges). La priorité dit la provenance, pas la pertinence | voir §10 ci-dessous ; audit de pertinence ouvert |

## Matrice

### §1–3. Nature de la mission, quasi-omniscience, posture

| Exigence | Implémentation | État réel | Preuves | Lacunes |
|---|---|---|---|---|
| Un modèle et non un jeu de données ni un RAG | mémoire exacte + vérificateur + moteur de dossiers + adaptateur visuel + **adaptateur linguistique L1** | 🧪 | `ARCHITECTURE.md` ; E2a mesuré ; L1 mesuré (`l1_text_qlora.json`) | L1 n'est qu'une mesure de référence (CPT ≈ 3 % du corpus) et n'est pas encore branché dans l'inférence unifiée. Le système reste surtout de la recherche structurée sur mémoire. |
| Connaître chaque acte « par cœur » (§2.1) | fiches témoins (2 443) + littérature paginée + **actes d'édition** | 🧪 | `witness` 2 443, `literature_page` 240 479 pages de 2 045 publications (base du 2026-12-07), `edition_act` 2 668 | Textes latins extraits acte par acte (D-020), OCR non corrigé ; rattachés aux témoins Karolin pour 49 seulement. Mémorisation paramétrique mesurée par L1 : faible (dates 2/57 ; +15 points sur la réponse la plus fréquente de chaque champ). |
| Distinguer fait, interprétation et hypothèse | 10 catégories épistémiques du vérificateur ; V8 (2026-12-07) | 🧪 | `tests/test_verifier*.py` | La catégorie reste déclarée par le producteur ; V8 la contrôle par règles : fait documenté → source primaire ou édition, observation directe → région, résultat expérimental → journal, interprétation → publication, marqueur modal → hypothèse. Pas d'inférence apprise du type. |

### §4–6. Ressources, dimensionnement, recherche en IA

| Exigence | Implémentation | État réel | Preuves | Lacunes |
|---|---|---|---|---|
| Quotas réels vérifiés avant tout lancement | `karolin.compute.preflight quota` (API Kaggle) | ✅ | COMPUTE_LOG : GPU 6 h/semaine, 4,55 h consommées au 2026-12-07 après E2b v2 (E1, L1, E2b v1 et v2) ; TPU 20 h, 0 h consommée | — |
| Contrôle avant lancement (modèle et jeu prêts) | `preflight check` + PREFLIGHT.json | ✅ | `kaggle/l1_text/PREFLIGHT.json`, `kaggle/e2b_lora/PREFLIGHT.json`, `kaggle/l2_train/PREFLIGHT.json` | Le préflight vérifie qu'un test CPU a réussi sur le commit soumis, pas que la configuration d'entraînement est bonne : L2 v1 l'a passé avec les défauts relevés par l'audit. |
| Benchmarks de débit avant de répartir les heures (§20) | E1 (vision) et L1 (texte) ont mesuré des débits GPU | 🧪 | `experiments/e1_output/` ; COMPUTE_LOG (L1 : 161 jetons/s sur un T4) | **TPU jamais mesuré** : le noyau de mesure `karolin-l2-tpu` est resté 10 h en file (2026-12-07, 08:16–18:37) sans tourner, puis a été supprimé. À 161 jetons/s, une passe sur 168 M jetons demanderait ≈ 290 h de T4. |
| Comparer des familles d'approches (§6, §21.1) | E1 : 3 fondations visuelles, kNN, sonde, HOG ; E2a contre E2b ; comparaison écrite des architectures candidates (`research/ai/ARCHITECTURES_CANDIDATES.md`) | 🧪 vision / ❌ texte | `e1_baselines.json`, `e2a_adapter_dinov3Hp.json`, `e2b_lora.json` | Aucune comparaison mesurée de stratégies d'entraînement texte (CPT, SFT, LoRA r = 32 contre r = 128, 8B contre 14B, réentraînement complet d'un 4B). Les architectures (a)–(d) ne sont pas toutes prototypées : seule (c) l'est. |

### §7. Architecture multimodale (8 espaces)

| Espace | Implémentation | État | Lacunes |
|---|---|---|---|
| 7.1 Perceptif | plongements DINOv2-L, DINOv3-H+, SigLIP2 ; adaptateur E2a ; pyramide d0 1024/2048 | 🧪 | Plongements globaux seulement. Ni régions, ni tuiles UHD, ni caractéristiques locales. |
| 7.2 Linguistique | corpus v0 de 168 M jetons ; corpus v1 pondéré ; adaptateur L1 | 🧪 | L1 mesuré : perplexité −18 %, invention 100 % → 9,3 %, dates non restituées ; CPT sur ≈ 3 % du corpus. |
| 7.3 Documentaire | mémoire exacte SQLite + FTS5 | ✅ | Pas de segmentation des actes en parties du discours diplomatique. |
| 7.4 Relationnel | tables acte–témoin–image–sceau–publication–souverain | 🧪 | `proposition_dependency` vide (0 ligne). Pas de graphe des personnes (chanceliers, notaires). |
| 7.5 Temporel | `chronology()`, années des témoins | 🧪 | Pas de modèle des règnes ni de datation fine. |
| 7.6 Conceptuel | facettes des spécifications de dossiers ; ontologie dérivée du schéma réel (`knowledge/ontology/ontology.json`) | 🧪 | Pas d'ontologie diplomatique fine (parties du discours, offices, matrices). |
| 7.7 Épistémique | vérificateur V1–V8, 10 statuts | 🧪 | Pertinence citation → affirmation : contrôle **déterministe** V7 depuis le 2026-12-07 (ancres, mots de contenu, négation, longueur) ; contrôle d'implication appris (C3) absent. |
| 7.8 Hypothétique | hypothèses H*, prédictions et tests dans les dossiers | 🧪 | Hypothèses rédigées à la main dans les spécifications ; pas de génération autonome. |

### §8. Mémoire scientifique exhaustive

| Exigence | Implémentation | État réel | Preuves | Lacunes |
|---|---|---|---|---|
| Cote, anciennes cotes, institution, date, lieu, bénéficiaire | colonnes `witness` | ✅ (site Karolin) | 2 443 lignes | Les anciennes cotes ne sont pas un champ structuré. |
| Texte intégral, transcription diplomatique, traduction, variantes | `karolin.acts.extract` → `edition_act` + FTS ; `karolin.acts.align` → `edition_act_link` ; API/MCP `search_edition_acts`, `get_edition_act`, `get_witness.edition_texts` | 🧪 | **2 668 actes** de 50 éditions (MGH DD 1–4, Bouquet t. 4–24, Charles III, Louis IV, Lothaire-Louis V, Philippe Ier, Philippe Auguste, Layettes, Pardessus…) ; segmentation 34/40 correcte aux deux bornes sur échantillon tenu à l'écart (version 2), 11/15 pour les 88 actes ajoutés en version 3 (OCR des noms, souscriptions capétiennes) (`evaluation/results/acts_extraction.json`) ; 7 liens forts (cote) + 42 probables (métadonnées, lus) | OCR non corrigé ; texte et apparat séparés seulement pour l'apparat de bas de page ; **pas de variantes entre témoins, pas de traduction** ; Halphen-Lot et Lauer mal couverts (OCR) ; rappel de l'alignement faible. |
| Formulaire, signes de validation, monogramme, sceau, attaches | `monogram`, `seal_status`, `seal_type` ; `karolin.acts.formulae` | 🧪 | colonnes du site ; parties du discours sur les actes d'édition (2 603 à la version 2) (`research/acts/formulae_stats.json`) | Segmentation par signaux, non évaluée sur échantillon annoté ; monogrammes non décrits structurellement. |
| Régions des photographies justifiant les observations | table `region` | 🧪 | **76 régions** (souscriptions, d'après le catalogue) | 76 régions pour 4 153 images. Parent « présumé = recto, à vérifier par recalage ». |
| Recherches lexicale, structurée, chronologique, contradictoire, bibliographique | API + MCP | ✅ | suite de <!-- auto:tests -->147 tests<!-- /auto:tests --> ; outils MCP réels | Recherche sémantique texte absente. Recherche multimodale limitée à `similar_images` (global). |
| Mémoire exacte distincte de la mémoire neuronale | SQLite séparé des poids | ✅ | — | — |

### §9. Corpus Karolin

| Exigence | Implémentation | État | Preuves | Lacunes |
|---|---|---|---|---|
| Analyse intégrale du site | `karolin.sources.karolin_site` | ✅ | instantané + MANIFEST sha256 | — |
| R2 en lecture seule, manifeste vérifiable | `r2_inventory`, `karolin.manifest` | ✅ | 7 033 objets, 131,67 Go ; 4 153 photos, MD5 = ETag | — |
| Statuts de tradition (original, copie, faux…) | `tradition_class`, `is_original` | 🧪 | du site | Pas de contrôle croisé avec les éditions. |
| Multirésolution, tuiles, régions, coordonnées | pyramide d0 1024/2048 (Kaggle) | 🧪 | READY.json : 4 142 photos, 0 erreur | Pas de tuiles à pleine définition, pas d'analyse régionale. |
| Granularité fine (§9.2 : lignes, mots, signes) | — | ❌ | — | Aucune segmentation de lignes ni de caractères. |

### §10. Littérature

| Exigence | Implémentation | État | Preuves | Lacunes |
|---|---|---|---|---|
| Acquisition légale massive (HAL, Persée, IA, OpenAlex, dépôts) | `karolin.sources.*` avec robots.txt strict | 🧪 | 2 045 publications en texte, 240 479 pages (base du 2026-12-07 ; 1 867 et 224 891 à l'audit du 2026-12-06) ; 55 volumes d'éditions | Persée bloqué (robots.txt). 136 textes HAL écartés ; CORE laissé à la décision du commanditaire. Gallica, MGH dMGH, Regesta Imperii et CARo non exploités en texte. |
| Remonter bibliographies et citants | `karolin.sources.citations` | 🧪 | 4 189 références, 416 identifiées, 23 textes | Arrêté au budget de requêtes ; reprise possible. Pas de graphe des citants. |
| Pour chaque publication : thèses, méthode, preuves, contradictions | — | ❌ | — | Seuls existent la notice et le texte paginé. Pas d'extraction d'arguments. |
| Registre de couverture (localisé, acquis, lu, analysé, admis, utilisé) | `coverage()` + registres | 🧪 | `research/bibliography/` | « Analysé » et « utilisé à l'entraînement » ne sont pas comptés par publication. |
| Pertinence plutôt que volume | `karolin.training.relevance` (D-021) : palier et poids par page ; corpus v1 ordonné par palier | 🧪 | `evaluation/results/relevance.json` : sur le test jamais vu, 6/6 pages pertinentes gardées, 16/23 pages hors sujet à poids nul ; 54 % des mots pondérés | Le périphérique reste souvent à poids plein (précision 0,43). Étiquettes de l'agent, petits effectifs. Le noyau L1 actuel n'utilise pas encore le poids. |
| Quasi-doublons et indépendance | `karolin.training.near_dups` | ✅ | 701 paires, 187 groupes | — |

### §11–12. Sigillographie et reconstitution

| Exigence | Implémentation | État | Preuves | Lacunes |
|---|---|---|---|---|
| Identification d'un sceau → souverain | kNN sur plongements + adaptateur E2a | ✅ mesuré | T1 : 0,42 → 0,54 (CV groupée) | Exactitude 0,54 seulement. Ni dossier d'expertise complet (légende, type, matrice), ni référence aux catalogues. |
| Reconnaissance ouverte | AUROC mesurée en E1 | 🧪 | T1o : AUROC 0,69, FPR@95 = 1,0 | Inutilisable en l'état. E3 (conforme) non fait. |
| Matrice, empreintes d'une même matrice, appariement local géométrique | — | ❌ | — | E4 non commencé. |
| Reconstitution par fusion de preuves | — | ❌ | — | Non commencé. |
| Distinction sceau-type, matrice, empreinte, moulage | `seal_type` (Douët d'Arcq) | 🧪 | 96 types | Pas de table « matrice » ni « empreinte ». |

### §13. Paléographie et monogrammes

| Exigence | État | Lacunes |
|---|---|---|
| Monogrammes : détection, segmentation, structure, lettres, traits d'achèvement | ❌ | Seules existent 76 régions de souscription du catalogue. Rien n'est appris. |
| Comparaison de mains, sans conclure à l'autographie | ❌ | — |

### §14. Latin diplomatique et HTR

| Exigence | État | Lacunes |
|---|---|---|
| HTR (CATMuS, CREMMA) évalué | ✅ mesuré (non affiné) | Kraken CATMuS Medieval 1.6 : CER 3,11 % sur 855 lignes latines ≤ XIVe s. tenues à l'écart (chartes 3,78 %) ; souscriptions en lettres allongées non lues ; `read_handwriting` (API, MCP, CLI). TrOCR (4 modèles) comparé sur les mêmes lignes : CER 0,31–0,41, écarté. Priorité abaissée (D-025). |
| Transcription, expansion, traduction, annotation juridique | ❌ | Rien. |

### §15. Diplomatique

| Exigence | État | Lacunes |
|---|---|---|
| Reconnaître les parties du discours diplomatique | 🧪 | `karolin.acts.formulae` : invocation, intitulation, préambule, notification, exposé, dispositif, clauses finales, souscriptions, recognition, dates, apprécation ; signaux publiés ; non évalué sur échantillon annoté. |
| Personnel de chancellerie, production | 🧪 | P4 extrait les souscripteurs de recognition (2 150 clauses) ; pas de prosopographie. |

### §16–18. Pourquoi, moteur explicatif, énigmes

| Exigence | Implémentation | État | Preuves | Lacunes |
|---|---|---|---|---|
| Dossier explicatif versionné (§17.1) | `karolin.engine.dossier` + MCP | 🧪 | P4 v1 : 46 citations vérifiées, H1 indécidable ; tests `test_engine.py` | Étapes 2 (prémisse), 11 (biais de conservation et de numérisation) et 13 (pouvoir explicatif comparé) du cahier de continuation : partielles. |
| Distinguer formule authentique et commentaire éditorial | `karolin.epistemic.context` (D-019), intégré au moteur | 🧪 mesuré | contexte vérifié : notice préliminaire de l'éditeur (Bouquet t. 9, p. 674 imprimée) ; écartée de P4 v2 ; accord 26/29 sur l'échantillon C tenu à l'écart (`evaluation/results/context_classifier_p4.json`) | Étiquettes posées par l'agent ; seul P4 est couvert. Il faut une extension aux autres types de formules et une validation par un spécialiste. |
| Pertinence citation → affirmation | contrôle de pertinence en mode fenêtre et dans l'historiographie (D-019) | 🧪 | P1 v1 refait : 139 unités hors sujet écartées ; il reste un objet (sceau-gemme de Carloman) ; antériorité Geib 1891 | Contrôle lexical ; rappel imparfait. Pas encore appliqué au vérificateur V1–V6 lui-même. |
| Cas pilotes §18.1 | P4 v2, P1 v1 (après contrôle de pertinence) | 🧪 | `research/dossiers/` | Thierry III / Childebert III, monogrammes et matrices–monnaies : non commencés. |
| Antériorité avant toute « découverte » | `historiography()` | 🧪 | Wailly et Bautier retrouvés pour P4 | — |

### §19. Anti-hallucination

| Exigence | État | Preuves | Lacunes |
|---|---|---|---|
| Existence de la référence, citation exacte à la page, chronologie, indépendance (V1–V6) | 🧪 | tests adversariaux verts | **Faille critique trouvée le 2026-12-07** : V1–V6 validaient un énoncé inventé avec une citation quelconque (« de ») ; V6 comptait les sources sans rien exiger. Corrigé par V6 exigeant + V7 + V8 ; banc `evaluation/results/perturbation_bench.json` (500 énoncés vrais × 5 variantes fausses ; cible : 0 faux validé ; taux de faux rejets publié). |
| Pertinence, contexte et sens de la citation | 🧪 | V7 (`src/karolin/epistemic/verifier.py`) ; contexte formule/commentaire (D-019) | Contrôle déterministe seulement : une paraphrase libre qui change le sens sans changer les ancres n'est pas vue. Contrôle d'implication appris (C3) à construire. |
| Abstention calibrée et évaluée | 🧪 | `karolin.inference.grounded` (D-022) ; `evaluation/results/grounded_inference.json` : 0 affirmation fausse sur 9 911 questions sur des témoins tenus à l'écart. Test jamais utilisé pour régler le système (B2, 4 220 questions) : 3 124 réponses exactes et 1 096 abstentions correctes ; 422/422 témoins inventés refusés ; 589/589 prémisses fausses signalées et corrigées | **Portée surestimée** : B2 = 20 formulations × 211 témoins ; l'intervalle calculé sur 4 220 questions suppose autant de cas indépendants alors que la diversité réelle des formulations est de 20. Le jeu hors domaine ne compte que 10 questions. Toute question sans identifiant de témoin n'est pas prise en charge (ex. « Qui était le chancelier de Charles le Chauve en 870 ? »). Ce banc mesure une consultation déterministe de la base, pas l'esprit critique du modèle. Le banc ne couvre que les questions sur les champs des notices. Les questions ouvertes passent par le moteur de dossiers (V1–V6), mais leur taux d'erreur n'est pas mesuré à cette échelle. Questions et paraphrases sont écrites par l'agent. |
| Barrière de sortie pour un texte rédigé par un modèle | 🧪 | `gate_text` : seules les phrases qui reprennent une proposition validée sortent | Pas encore branchée sur L1 en génération réelle (L1 non chargeable sur ce conteneur : 15 Go de RAM). |

### §20–21. Entraînement

| Exigence | Implémentation | État | Preuves | Lacunes |
|---|---|---|---|---|
| L1 : LLM Qwen3-8B QLoRA, CPT + SFT, avant/après | `kaggle/l1_text` | 🧪 | `evaluation/results/l1_text_qlora.json` : val 9,65 → 7,92 ; sondes tenues à l'écart 9,6 % → 48,2 % (majorité 32,8 %) ; abstention 90,7 % (majorité 77,1 %) | CPT sur 0,96 M jetons sur 168 M. Dates 2/57. Adaptateur hors dépôt (SHA-256 dans ARTIFACTS_MANIFEST), non publié. |
| E2b : LoRA vision | `kaggle/e2b_lora` | ✅ mesuré, **non retenu** | `evaluation/results/e2b_lora.json` (pli 0) : T1 0,490 (gelé) → 0,604 (LoRA) contre 0,688 (E2a) ; T4 0,313 → 0,408 contre 0,554 ; T5 R@1 0,070 → 0,055 contre 0,249 | La LoRA (plus coûteuse) n'est pas retenue ; 4 époques seulement dans le budget. Reprise seulement avec adaptation auto-supervisée préalable. |
| E2a : adaptateur multitâche | `karolin.vision.adapter` | ✅ | `models/karolin_adapter_v0.pt` (sha256 a7e2e27b…), CV groupée | Non publié sur HF. |
| Stratégie TPU v5e-8 | `kaggle/l2_train` (KerasHub/JAX, LoRA réparti 2×4), testé sur CPU | ⏳ jamais exécuté | `kaggle/l2_train/PREFLIGHT.json` ; COMPUTE_LOG | Aucune session TPU exécutée. Mesure de débit restée 10 h en file puis supprimée ; L2 v1 retiré de la file (défauts : sauvegarde, accumulation, taux d'apprentissage, supervision, gabarit, mesure du CPT). L2 v3 en préparation. |
| Partitions sans fuite (même acte, même matrice, réimpressions) | groupes union-find (vision), publications + quasi-doublons (texte) | ✅ texte et photos / ❌ matrices | `evaluation/PROTOCOL.md` | Pas de groupes par matrice (données de matrice absentes). |

### §22. Validation

| Exigence | État | Lacunes |
|---|---|---|
| Protocole avant entraînement | ✅ | `evaluation/PROTOCOL.md` |
| Baselines vision | ✅ | `e1_baselines.json` |
| 18 compétences (cahier de continuation §15) avec seuils | 🧪 | `evaluation/COMPETENCES.md` (généré depuis `evaluation/results/competences.json`) : 8 mesurées, 3 partielles, 7 non mesurées sur 18. Pas de seuil d'acceptation fixé ; l'« examen par cœur » (phase A d'`OBJECTIF.md`) n'existe pas. |
| Comparaison avec des LLM généralistes | ❌ | À déclarer infaisable sans coût, sauf via les sondes L1 « avant » (Qwen3-8B de base). |
| Dossiers pour validation experte | 🧪 | P4 v1 prêt à relire ; non transmis. |

### §23. Couplage Claude (MCP)

| Opération exigée | État |
|---|---|
| Rechercher dans la littérature ; rechercher des actes ; dossier d'un acte ; chronologie ; contre-exemples ; statistiques ; vérifier une affirmation ; dossier de preuves ; **répondre de façon vérifiée** | ✅ <!-- auto:outils -->29 outils<!-- /auto:outils --> MCP (`integration/mcp_server.py`, nombre généré par `python -m karolin.docs_sync`) ; 13 testés par un client MCP réel le 2026-12-06, les suivants par l'API et la CLI |
| Identifier un sceau ; comparer des sceaux | 🧪 `similar_images` (global, image du corpus seulement ; pas d'image nouvelle) |
| Empreintes d'une matrice ; reconstitution ; monogrammes ; écriture ; transcription ; traduction ; formulaires ; planches | ❌ |

### §25. Livraison

| Exigence | État | Lacunes |
|---|---|---|
| Code, configurations, reproduction | ✅ | dépôt public. Dépendances non verrouillées (pas de lockfile). |
| Poids publiés + SHA-256 + rechargement depuis un environnement propre | 🧪 | Adaptateur L1 publié en jeu Kaggle **privé** (`karolin-l1-adapter-v1`, SHA-256 au manifeste) ; rechargé dans un conteneur Kaggle neuf : empreintes conformes, tirage reproduit, mais comportement seulement en partie reproduit sur la base bf16 (abstention 71,4 % contre 90,7 %) → servir sur la base NF4 (`evaluation/results/l1_reload.json`). Rien n’est publié sur HF. L2 : conversion exacte vers PEFT et noyau de rechargement CPU prêts (`karolin.training.l2_export`, `kaggle/l2_reload`, test fumée 9/9 identiques) ; version de service int8 pour machine de 15 Go (`karolin.inference.int8`, 8B de base mesuré : 9,9 Go de mémoire) et outil `ask_model` sous barrière ; **L2 pas entraîné** (v1 retiré de la file le 2026-12-07 pour défauts ; v3 en préparation). |
| Journaux d'entraînement réels, courbes | 🧪 | E2a seulement. |
| Carte du modèle, registre des lacunes | ✅ | Carte du modèle : `deployment/MODEL_CARD.md` (composants, bases exactes, gains mesurés, usage, données, calcul, chargement, limites). Ce registre tient lieu de registre des lacunes. |

## Ordre d'exécution qui découle de l'audit

1. **§12 / §14** : détecteur « formule authentique ou commentaire éditorial » + contrôle de
   pertinence, intégrés au moteur ; P4 v2 ; P1 v2 restreint aux sceaux royaux.
2. **§5 / §8 (priorité absolue)** : extraction acte par acte depuis les éditions en mémoire. Texte
   séparé de l'apparat ; numéro d'acte, date, cote ; alignement sur les témoins par les cotes.
   → **fait en version 2 (D-020)** : 2 603 actes, segmentation et numéros contrôlés, alignement
   fort + probable, formulaire segmenté. Reste : correction d'OCR, variantes, alignement plus large.
3. **§10** : score de pertinence par page ; corpus v1 pondéré. → **fait (D-021)**. Reste :
   l'échantillonnage pondéré dans le prochain noyau texte.
4. **L1 / E2b** : récupérer les résultats réels dès qu'ils sortent de la file. → **L1 mesuré** ;
   E2b v1 en erreur (défaut corrigé), **v2 mesuré puis écarté** (E2a conservé).
5. **§20** : noyau de mesure TPU (CPU-testé avant soumission). → resté 10 h en file sans tourner, supprimé ;
   L2 v1 retiré de la file pour défauts (audit du 2026-12-07) ; L2 v3 en préparation (étape 0.4).
6. **§22** : banc d'évaluation des compétences, avec les tâches réellement mesurables.
7. **§25** : publication HF + test de rechargement depuis un clone propre.

### Connaissance de la littérature pour l'étude et l'inédit (D-025, 2026-12-07)
| Exigence (cahier §11, §16-17, conclusion) | État | Preuve / limite |
|---|---|---|
| Identifier les questions non résolues, débats, anomalies signalées | 🧪 | `lit_open_question` (1 795 passages dont 141 doublons entre publications écartés) ; relevé brut 0,55 [0,40–0,69], filtre appris 0,74 [0,54–0,88] avec rappel 0,77 sur les mêmes 40 extraits de test (`evaluation/knowledge/open_questions_filter.json`) ; annotations par Claude, non relues par un spécialiste ; rappel du relevé lexical lui-même non mesuré |
| Ne pas confondre la répétition de travaux anciens avec une contribution nouvelle | 🧪 | `novelty_check` : verdict relatif au corpus lu ; recherche lexicale (paraphrase sans mot commun non vue) ; index sémantique à faire |
| Chercher de nouvelles relations (régularités, exceptions) | 🧪 | `pattern_candidates` : 237 candidats testés (Fisher+BH, règles, débuts/abandons) ; la plupart déjà décrits dans la littérature (vérifié) ; les 8 « non trouvés » sont connus (corpus allemand sur les chancelleries ottoniennes absent) |
| Mettre à l'épreuve chaque hypothèse avant de l'avancer | ✅ outil / 🧪 portée | `test_hypothesis` (API, MCP) : table 2×2, Fisher, exceptions nommées avec extrait, comparaisons, nouveauté ; années des actes : 19/19 justes sur tirage tenu à l'écart (abstention 52 %, `evaluation/knowledge/act_years_eval.json`) ; actes carolingiens peu datés (années de règne non converties) |
| Connaître chaque sceau royal, sa légende, ses observations | 🧪 | `sovereign_atlas` : 34 souverains avec types Douët, 40 avec légendes relevées, 63 avec passages ; 71 sans rien → Dalas 1991 et Nielen 2011 manquent |
| Connaître les monogrammes | 🧪 | 3 607 passages ; traits (losange, croix, trait d'achèvement…) repérés par mots ; aucune typologie visuelle |
