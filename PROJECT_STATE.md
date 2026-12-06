# PROJECT_STATE — point de reprise

Dernière mise à jour : 2026-12-06 soir (session Claude Code, branche `claude/determined-dirac-l2gm82`).

## Environnement
```
source ~/.config/karolin/secrets.env && export PYTHONPATH=src
python3 -m karolin.kb.build                       # reconstruit knowledge/karolin.db (~2,3 Go, ~55 s)
python3 -m pytest -q tests                        # 49 tests (répertoires temporaires non conservés)
python3 -m karolin.acts.extract && python3 -m karolin.acts.align   # actes des éditions (~1 min) puis reconstruire la base
python3 -m karolin.training.text_corpus --tokenizer Qwen/Qwen3-8B   # corpus v0 (~5 min)
python3 -m karolin.training.probes                # sondes en livre fermé
python3 -m karolin.compute.preflight check|push|quota kaggle/<noyau>
```
Secrets : `~/.config/karolin/secrets.env` (hors dépôt, mode 600). Cloudflare : lecture seule stricte.

## État réel (vérifié)
- Mémoire exacte : 2 443 témoins, 96 types de sceaux, 139 souverains, 13 206 propositions éditoriales,
  5 239 notices de publications ; **littérature en texte : 1 867 publications,
  224 891 pages** (dont éditions de sources et ouvrages de référence : 55 volumes, 43 666 pages —
  Sickel *Acta*, Böhmer-Mühlbacher, *Capitularia*, Bouquet *RHF* t. 1–24, MGH DD Germ. t. 1–4,
  Teulet, Delisle, Soehnée, Prou, Douët d'Arcq, Wailly, Giry, Bresslau, Mabillon, *Nouveau traité*…) (IA volumes entiers 229, articles des premiers volumes Persée 1 075, OpenAlex ~163,
  KAROLINDataset 264, dépôts du commanditaire 9 dont Nielen : *rois chevelus*, *Le corpus…*,
  *Crystal clear* 2026). Aucune page HAL mise en quarantaine (D-013) n'est dans la base (vérifié).
- **Composants du modèle**
  - E2a KAROLIN-Adapter (vision) : **entraîné, gain mesuré** (CV groupée 5 plis, dinov3Hp) —
    voir `evaluation/results/e2a_adapter_dinov3Hp.json` ; modèle `models/karolin_adapter_v0.pt` (non versionné).
  - L1 LLM (Qwen3-8B QLoRA) : noyau `kaggle/l1_text`, tests CPU réussis, préflight **PRÊT**,
    soumis sur Kaggle (`arsenegomez/karolin-l1-text-qlora` v1, T4 unique, budget 2,5 h).
  - E2b (LoRA vision sur DINOv3-H+) : noyau `kaggle/e2b_lora`, préflight PRÊT, soumis (`arsenegomez/karolin-e2b-lora`, en file).
  - Vérificateur V1–V6, API, CLI, serveur MCP : vérifiés.
  - **Moteur explicatif R1** (`karolin.engine.dossier`, outils MCP `build_dossier`/`get_dossier`) :
    dossiers `research/dossiers/P4_recognitions/v2` (contrôle de contexte D-019 : citation éditoriale
    Arnulfus écartée) et `P1_iconographie_feminine/v1` (contrôle de pertinence : sceau-gemme de Carloman,
    antériorité Geib 1891).
- **Actes d'édition (D-020)** : 2 603 actes extraits un par un de 50 éditions (`edition_act` + FTS ;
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
- Quasi-doublons : `research/training/near_duplicates.jsonl` (187 groupes) ; corpus v1 avec `--near-dups`.

## Prochaines commandes
1. Quand L1 est COMPLETE :
   `kaggle kernels output arsenegomez/karolin-l1-text-qlora -p /tmp/l1_out` puis lire `l1_results.json`
   (gain avant/après : perplexité val, sondes tenues à l'écart / vues, taux d'invention) et consigner
   dans `registers/COMPUTE_LOG.md`, `registers/TASKS.md` (L1), `ARCHITECTURE.md`.
   Si ERROR : `kaggle kernels logs …` ; l'adaptateur CPT est sauvé à part (`l1_adapter_cpt`).
2. E2b (`arsenegomez/karolin-e2b-lora`, soumis, en file) : `kaggle kernels output … -p /tmp/e2b_out`,
   lire `e2b_results.json` (gelé / adaptateur / LoRA sur le pli 0, gains appariés).
3. Corpus v1 : `python -m karolin.training.text_corpus --out data/training/text_v1 --near-dups
   research/training/near_duplicates.jsonl --tokenizer Qwen/Qwen3-8B` (v0 reste figé pour L1).
4. Nouveaux dossiers : écrire une spécification dans `research/dossiers/specs/` puis
   `python -m karolin.engine.dossier research/dossiers/specs/<id>.json`.

## Limites connues (déclarées)
- L1 v0 sur un seul T4 ne consomme qu'une petite part du corpus (quelques millions de jetons sur 168 M) :
  c'est une mesure de référence, pas l'entraînement final (voie suivante : 2×T4 DDP ou TPU 20 h/semaine).
- Textes latins des actes : extraits (D-020) mais OCR non corrigé, sans variantes ni traduction, alignement
  faible ; HTR absent ; moteur explicatif R1 en phase pilote
  (contrôle de contexte mesuré sur échantillons annotés par l'agent, non validé par un spécialiste).
- Audit complet exigence par exigence : `registers/REQUIREMENTS_MATRIX.md`.
- Aucun poids publié sur Hugging Face (vérifié par API) ; L1 et E2b en file d'attente Kaggle, aucun résultat.
- HAL : 136 textes mis à l'écart (robots.txt) ; option CORE écrite mais non exécutée (décision du commanditaire).
