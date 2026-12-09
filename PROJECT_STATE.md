# PROJECT_STATE — point de reprise

Dernière mise à jour : 2026-12-07 après-midi (session Claude Code, branche `claude/determined-dirac-l2gm82`).

**Priorité du commanditaire (D-025)** : la mission principale est la connaissance de TOUTE la littérature, des sceaux,
légendes et monogrammes, pour une étude future (modèle + Claude) qui doit produire des hypothèses NOUVELLES et de
l'inédit, jamais répéter ce qui est dit. L'analyse visuelle est secondaire.

- **L2 v3 terminé (2026-12-09, TPU v5e-8, 6 h 41)** : sur 356 questions tenues à l'écart, exactitude 0,24 → 0,72, invention sur questions sans réponse 0,53 → 0,03 ; faibles : monogrammes (0/15), légendes (2/15), témoins d'un souverain (0,26), types de sceaux (0,35), plan d'outils (0,39). Résultats `evaluation/results/l2_tpu.json` ; adaptateur `karolin-l2-adapter-v1` ; rechargement CPU + int8 en cours (`karolin-l2-reload-test`), puis mesure sous barrière universelle (D-031).

## Environnement
```
source ~/.config/karolin/secrets.env && export PYTHONPATH=src
python3 -m karolin.kb.build                       # reconstruit knowledge/karolin.db (~2,3 Go, ~55 s)
python3 -m pytest -q tests                        # tests (nombre : bloc généré sous ce cadre)
python3 -m karolin.acts.extract && python3 -m karolin.acts.align   # actes des éditions (~1 min) puis reconstruire la base
python3 -m karolin.training.relevance             # paliers de pertinence par page (~10 min) ; --eval : mesure
python3 -m karolin.training.text_corpus --out data/training/text_v1 --near-dups research/training/near_duplicates.jsonl \
    --relevance data/training/relevance_pages.jsonl --tokenizer Qwen/Qwen3-8B   # corpus v1 pondéré (v0 figé)
python3 -m karolin.training.probes                # sondes en livre fermé
python3 -m karolin.compute.preflight check|push|quota kaggle/<noyau>
python3 -m karolin.knowledge.scan                 # questions ouvertes, légendes, monogrammes, passages sigillaires (~4 min)
python3 -m karolin.knowledge.atlas                # atlas par souverain (sceaux + monogrammes + lacunes)
python3 -m karolin.knowledge.patterns             # candidats à l'inédit (régularités, exceptions) + nouveauté (~1 min)
python3 -m karolin.knowledge.anteriority          # antériorités : première attestation affirmée vs mémoire datée
python3 -m karolin.knowledge.novelty "énoncé"     # déjà formulé ? passages les plus proches
python3 -m karolin.sources.deposit <fichier|dossier>   # dépôt du commanditaire (PDF, .docx), toujours en entraînement
```
Suite : <!-- auto:tests -->159 tests<!-- /auto:tests --> ; serveur MCP : <!-- auto:outils -->29 outils<!-- /auto:outils --> (nombres générés : `python -m karolin.docs_sync`).
Secrets : `~/.config/karolin/secrets.env` (hors dépôt, mode 600). Cloudflare : lecture seule stricte.

## État réel (vérifié)
- Mémoire exacte : 2 443 témoins, 96 types de sceaux, 139 souverains, 13 206 propositions éditoriales,
  5 239 notices de publications ; **littérature en texte : 2 045 publications,
  240 479 pages** (requête sur la base du 2026-12-07 soir) (dont éditions de sources et ouvrages de référence : 55 volumes, 43 666 pages —
  Sickel *Acta*, Böhmer-Mühlbacher, *Capitularia*, Bouquet *RHF* t. 1–24, MGH DD Germ. t. 1–4,
  Teulet, Delisle, Soehnée, Prou, Douët d'Arcq, Wailly, Giry, Bresslau, Mabillon, *Nouveau traité*…) (IA volumes entiers 229, articles des premiers volumes Persée 1 075, OpenAlex ~163,
  KAROLINDataset 264, dépôts du commanditaire 9 dont Nielen : *rois chevelus*, *Le corpus…*,
  *Crystal clear* 2026). Aucune page HAL mise en quarantaine (D-013) n'est dans la base (vérifié).
- **Composants du modèle**
  - E2a KAROLIN-Adapter (vision) : **entraîné, gain mesuré** (CV groupée 5 plis, dinov3Hp) —
    voir `evaluation/results/e2a_adapter_dinov3Hp.json` ; modèle `models/karolin_adapter_v0.pt` (non versionné).
  - L1 LLM (Qwen3-8B QLoRA) : **entraîné et mesuré** (2026-12-07, 2,44 h T4) —
    `evaluation/results/l1_text_qlora.json`. Perplexité 9,65 → 7,92 ; sondes tenues à l'écart :
    exactitude 48,2 % (réponse la plus fréquente : 32,8 %), abstention 90,7 % (77,1 %), invention 9,3 % ;
    dates 2/57. CPT ≈ 3 % du corpus : mesure de référence. Adaptateurs dans `models/l1_text_qlora_v1/`
    (non versionnés, SHA-256 dans ARTIFACTS_MANIFEST), non publiés, non branchés dans l'inférence.
  - E2b (LoRA vision sur DINOv3-H+) : v1 en ERREUR (défaut du code, cible InfoNCE sur CPU, 0,22 h) ;
    corrigé et testé (`tests/test_vision_device.py`, fumée avec perte d'instance) ; v2 exécutée (1,08 h) :
    LoRA > gelé mais < adaptateur E2a → **écarté**, E2a conservé (`evaluation/results/e2b_lora.json`).
  - **Vérificateur V1–V8** (faille de l'audit du 2026-12-07 corrigée : une citation quelconque ne valide plus un
    énoncé) : V6 exigeant, V7 liaison énoncé–preuve, V8 type contrôlé. Banc de perturbations
    (`python -m karolin.evaluation.perturbation_bench`) : 0 variante fausse validée sur 12 182 (5 tirages), 0 faux rejet
    sur 3 552 énoncés vrais ; l'ancien V1–V2 en aurait accepté ≈ 90 %. Limite : énoncés vrais proches de leur citation
    (paraphrases libres : contrôle appris C3 à venir). API, CLI, serveur MCP : vérifiés.
  - **Inférence vérifiée (D-022)** `karolin.inference.grounded` : outil MCP `answer_question`, CLI
    `karolin ask "…"`. Banc `python -m karolin.evaluation.grounded_eval` : 0 affirmation fausse sur
    9 911 questions (test B2 jamais utilisé pour régler : 4 220/4 220 correctes ; 422 témoins inventés
    refusés ; 589 prémisses fausses corrigées). Couvre les champs des notices ; les questions
    ouvertes passent par le moteur de dossiers.
  - **Moteur explicatif R1** (`karolin.engine.dossier`, outils MCP `build_dossier`/`get_dossier`) :
    dossiers `research/dossiers/P4_recognitions/v2` (contrôle de contexte D-019 : citation éditoriale
    Arnulfus écartée) et `P1_iconographie_feminine/v1` (contrôle de pertinence : sceau-gemme de Carloman,
    antériorité Geib 1891).
- **Actes d'édition (D-020)** : 2 668 actes (version 3, 2026-12-07) extraits un par un de 50 éditions (`edition_act` + FTS ;
  textes dans `data/acts/acts.jsonl`, non versionné ; index `research/acts/acts_index.jsonl`) ;
  segmentation 34/40 correcte aux deux bornes sur échantillon tenu à l'écart ; liens aux témoins :
  7 forts (cote imprimée) + 42 probables (métadonnées, lus) ; formulaire segmenté
  (`karolin.acts.formulae`, `research/acts/formulae_stats.json`) ; outils MCP `search_edition_acts`,
  `get_edition_act`, et `get_act_dossier` renvoie les textes d'édition liés.
- Corpus texte v0 : `data/training/text_v0/` (non versionné) = jeu Kaggle privé `arsenegomez/karolin-text-v0`
  (≈ 168 M jetons en train ; partitions par publication sans fuite ; manifeste copié dans
  `research/training/text_v0_manifest.json`).
- Suivi des citations : arrêté au budget de requêtes (4 189 références, 416 identifiées, 23 textes) ;
  reprise : `python -m karolin.sources.citations --max-queries 40000 --sources …` (cache conservé).
- Quasi-doublons : `research/training/near_duplicates.jsonl` (187 groupes).
- **Pertinence (D-021)** : palier par page (`karolin.training.relevance`). Test jamais vu : 6/6 pages
  pertinentes gardées, 16/23 pages hors sujet à poids nul, mais le périphérique reste souvent à poids
  plein (précision 0,43). 54 % des mots pondérés. Corpus v1 `data/training/text_v1/` (non versionné)
  ordonné par palier ; manifeste `research/training/text_v1_manifest.json`.

## Connaissance de la littérature pour l'étude (D-025, 2026-12-07)
- Outils MCP/API pour la session d'étude : `novelty_check`, `open_questions`, `seal_legends`, `monogram_passages`,
  `pattern_candidates`, `sovereign_atlas`, `test_hypothesis`, `list_traits` (<!-- auto:outils -->29 outils<!-- /auto:outils --> au total). Tables `lit_*`,
  `pattern_candidate` dans la base.
- `test_hypothesis` : toute hypothèse de l'étude se confronte aux 2 668 actes des éditions, aux 2 443 témoins ou aux 96 types de sceaux
  (traits nommés ou `re:` sur le latin normalisé ; Fisher ; exceptions nommées ; comparaisons ; nouveauté).
- Mesures : questions ouvertes : relevé brut 0,55 [0,40–0,69], filtre appris 0,74 [0,54–0,88] (rappel 0,77) sur 40 extraits
  de test ; nouveauté : retrouve comme connu
  le titre *Romanorum* d'Otton II (981) ; fouille v2 : 237 candidats, 8 non trouvés dans le corpus lu (connus :
  lacune du corpus allemand) ; années des actes 19/19 justes (tirage tenu à l'écart), émetteurs départagés 271/273.
- Lacunes majeures : Dalas 1991 (sceaux des rois) et Nielen 2011 (sceaux des reines) non acquis ; 71 souverains
  ou reines sans aucune donnée sigillaire dans le corpus lu.
- HTR : Kraken CATMuS, CER 3,11 % (chartes 3,78 %) ; souscriptions en lettres allongées non lues ; TrOCR (4 modèles)
  comparé sur les mêmes lignes : CER 0,31–0,41, écarté.
- **L2 v3 (TPU) soumis** le 2026-12-07 à 23:25 : `arsenegomez/karolin-l2-train` v1 (jeu `karolin-grounded-sft-v3`, budget 8 h,
  points de contrôle toutes les 30 min, gabarit Qwen3). Resté en file d'attente v5e-8 jusqu'au 2026-12-08 06:40 UTC
  (aucun quota consommé) ; basculé sur TPU v6e-8 (D-029), resté 11 h 20 en file sans démarrer ;
  **ramené sur v5e-8** (D-030, pas de capacité v6e signalée) : `arsenegomez/karolin-l2-train` v1 resoumis le 2026-12-08 à
  18:02 UTC, délai plafonné à 9 h, en file d'attente.
- **Index sémantique (e5-base, révision figée d1287505…)** : `data/knowledge/sem_index` **complet**, assemblé le
  2026-12-08 (15:40 UTC) à partir de s0/s1 (base, arrêtés par le budget) et c0…c3 (reprise, tous terminés sans arrêt) :
  **493 808 morceaux = 100 % des éligibles** (toutes partitions et tous paliers, vérifié contre le corpus v1),
  `partiel: false`, empreintes de chaque tranche contrôlées, aucun doublon. Requête témoin (« monogramme complété de
  la main du roi ») : BEC 1946 (Vollziehungsstrich), Giry, recueil des actes ; un voisin sur cinq est un fragment
  d'OCR bruité (bruit du corpus, pas de l'index).
- **Service de L2 sur machine de 15 Go** (`karolin.inference.int8`, `karolin.inference.reader`, outil MCP `ask_model`) :
  LoRA fusionné + int8 par ligne, PyTorch seul ; Qwen3-8B : 8,8 Go, mémoire max 9,9 Go, ~22 s par réponse sur 4 cœurs.
  Le noyau `kaggle/l2_reload` produit `l2_int8/` après l'entraînement ; le placer et définir `KAROLIN_L2_DIR`.
  Barrière : une valeur ne sort que si elle est mot pour mot dans la preuve montrée, puis V1–V6.
- **Jeux de L2 v2 (D-026)** : `karolin.training.audit` contrôle chaque exemple (0 erreur sur v2) ; lecture fidèle
  étendue à la littérature (`data/training/grounded_sft_v2`, jeu privé `karolin-grounded-sft-v2`) ; corpus de CPT
  nettoyé au chargement ; repli automatique en cas de saturation mémoire du TPU ; outil `ask_model_literature`.

## Prochaines commandes
1. Quand `arsenegomez/karolin-l2-train` est terminé : `kaggle kernels output arsenegomez/karolin-l2-train -p <dossier>`,
   consigner `l2_results.json` (avant/après, débit, `adaptation`) dans `evaluation/results/l2_tpu.json`.
   Après L2 : `make_adapter_dataset.py` → jeu privé `karolin-l2-adapter-v1` → `preflight push kaggle/l2_reload`
   (CPU) → télécharger `l2_int8/` (≈ 9 Go) → `KAROLIN_L2_DIR=… python -m karolin.inference.reader --eval 64`.
2. Noyau texte suivant : échantillonnage selon `weight` du corpus v1. Le CPT complet n'est pas
   faisable sur T4 (≈ 290 h) : mesurer d'abord le débit TPU (noyau de mesure testé sur CPU).
3. Nouveaux dossiers : écrire une spécification dans `research/dossiers/specs/` puis
   `python -m karolin.engine.dossier research/dossiers/specs/<id>.json`.

## Limites connues (déclarées)
- L1 n'a consommé que 0,96 M jetons sur 168 M : c'est une mesure de référence, pas l'entraînement
  final. Les dates des notices ne sont pas restituées.
- Textes latins des actes : extraits (D-020) mais OCR non corrigé, sans variantes ni traduction, alignement
  faible ; HTR mesuré sur CATMuS (Kraken, CER 3,1 %) mais souscriptions en lettres allongées non lues ; moteur explicatif R1 en phase pilote
  (contrôle de contexte mesuré sur échantillons annotés par l'agent, non validé par un spécialiste).
- Audit complet exigence par exigence : `registers/REQUIREMENTS_MATRIX.md` ; carte du modèle : `deployment/MODEL_CARD.md`.
- Aucun poids publié sur Hugging Face (vérifié par API). L1 mesuré ; E2b v2 mesuré puis écarté (E2a conservé).
- HAL : 136 textes mis à l'écart (robots.txt) ; option CORE écrite mais non exécutée (décision du commanditaire).
