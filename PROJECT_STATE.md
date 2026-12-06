# PROJECT_STATE — point de reprise

Dernière mise à jour : 2026-12-06 soir (session Claude Code, branche `claude/determined-dirac-l2gm82`).

## Environnement
```
source ~/.config/karolin/secrets.env && export PYTHONPATH=src
python3 -m karolin.kb.build                       # reconstruit knowledge/karolin.db (~1,7 Go, ~40 s)
python3 -m pytest -q tests                        # 28 tests
python3 -m karolin.training.text_corpus --tokenizer Qwen/Qwen3-8B   # corpus v0 (~5 min)
python3 -m karolin.training.probes                # sondes en livre fermé
python3 -m karolin.compute.preflight check|push|quota kaggle/<noyau>
```
Secrets : `~/.config/karolin/secrets.env` (hors dépôt, mode 600). Cloudflare : lecture seule stricte.

## État réel (vérifié)
- Mémoire exacte : 2 443 témoins, 96 types de sceaux, 139 souverains, 13 206 propositions éditoriales,
  4 885 notices bibliographiques (3 677 uniques) ; **littérature en texte : 1 791 publications,
  176 853 pages** (IA volumes entiers 229, articles des premiers volumes Persée 1 075, OpenAlex ~163,
  KAROLINDataset 264, dépôts du commanditaire 9 dont Nielen : *rois chevelus*, *Le corpus…*,
  *Crystal clear* 2026). Aucune page HAL mise en quarantaine (D-013) n'est dans la base (vérifié).
- **Composants du modèle**
  - E2a KAROLIN-Adapter (vision) : **entraîné, gain mesuré** (CV groupée 5 plis, dinov3Hp) —
    voir `evaluation/results/e2a_adapter_dinov3Hp.json` ; modèle `models/karolin_adapter_v0.pt` (non versionné).
  - L1 LLM (Qwen3-8B QLoRA) : noyau `kaggle/l1_text`, tests CPU réussis, préflight **PRÊT**,
    soumis sur Kaggle (`arsenegomez/karolin-l1-text-qlora` v1, T4 unique, budget 2,5 h).
  - E2b (LoRA vision sur DINOv3-H+) : jeu d'images d0 **prêt** (4 142 photos, 0 erreur) ; noyau à écrire.
  - Vérificateur V1–V6, API, CLI, serveur MCP : vérifiés.
- Corpus texte v0 : `data/training/text_v0/` (non versionné) = jeu Kaggle privé `arsenegomez/karolin-text-v0`
  (≈ 168 M jetons en train ; partitions par publication sans fuite ; manifeste copié dans
  `research/training/text_v0_manifest.json`).
- Suivi des citations (`karolin.sources.citations`) : en cours en tâche de fond ; reprise possible
  (fichiers `research/bibliography/citations.jsonl`, `coverage_citations.jsonl`, cache `data/cache/`).

## Prochaines commandes
1. Quand L1 est COMPLETE :
   `kaggle kernels output arsenegomez/karolin-l1-text-qlora -p /tmp/l1_out` puis lire `l1_results.json`
   (gain avant/après : perplexité val, sondes tenues à l'écart / vues, taux d'invention) et consigner
   dans `registers/COMPUTE_LOG.md`, `registers/TASKS.md` (L1), `ARCHITECTURE.md`.
   Si ERROR : `kaggle kernels logs …` ; l'adaptateur CPT est sauvé à part (`l1_adapter_cpt`).
2. Écrire `kaggle/e2b_lora` (pli 0 tenu à l'écart ; gelé / adaptateur / LoRA comparés sur les mêmes requêtes),
   test CPU, PREFLIGHT (`inputs_ready: ["arsenegomez/karolin-d0-images"]`), préflight, soumission.
3. Après la fin du suivi des citations : reconstruire KB + corpus (v1) avec les textes acquis.

## Limites connues (déclarées)
- L1 v0 sur un seul T4 ne consomme qu'une petite part du corpus (quelques millions de jetons sur 168 M) :
  c'est une mesure de référence, pas l'entraînement final (voie suivante : 2×T4 DDP ou TPU 20 h/semaine).
- Textes latins des actes et HTR absents ; moteur explicatif (R1) non construit.
- HAL : 136 textes mis à l'écart (robots.txt) ; option CORE écrite mais non exécutée (décision du commanditaire).
