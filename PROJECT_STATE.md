# PROJECT_STATE — point de reprise

Dernière mise à jour : 2026-12-06 (session Claude Code, branche `claude/determined-dirac-l2gm82`).

## Environnement
```
source ~/.config/karolin/secrets.env && export PYTHONPATH=src
python3 -m karolin.kb.build            # reconstruit knowledge/karolin.db (~29 Mo) depuis l'instantané
python3 -m pytest -q tests             # 18 tests
python3 -m karolin.cli stats           # statistiques du corpus
```
Secrets : `~/.config/karolin/secrets.env` (hors dépôt, mode 600) — voir `deployment/SECRETS.md`.

## État réel (vérifié)
- Instantané Karolin + inventaire R2 (7 033 objets, 131,67 Go) + manifeste images (4 223 apparitions,
  4 153 photographies uniques, 4 212 disponibles dans R2, 11 manquantes, 698 orphelins).
- Mémoire exacte SQLite+FTS5 : 2 443 témoins, 96 types de sceaux Douët d'Arcq, 3 677 publications,
  139 souverains, 13 206 propositions éditoriales typées.
- Vérificateur V1–V6, API, CLI, serveur MCP (10 outils, testé avec un client stdio réel).
- Protocole d'évaluation et partitions groupées sans fuite (`evaluation/`).
- KAROLIN-Adapter v0 implémenté et testé mécaniquement (aucun résultat d'entraînement encore).

## En cours
- **E1 (Kaggle T4×2)** : noyau `arsenegomez/karolin-e1-embeddings`, soumis le 2026-12-06 vers 14:13 UTC.
  Suivi : `experiments/e1_status.log`.

## Prochaine commande (quand E1 est COMPLETE)
```
kaggle kernels output arsenegomez/karolin-e1-embeddings -p /tmp/e1_out
python3 -m karolin.evaluation.visual_eval --emb-dir /tmp/e1_out --out evaluation/results/e1_baselines.json
python3 experiments/e2_adapter/run_e2a.py --emb-dir /tmp/e1_out --keys <meilleure>:cls,<meilleure>:avg \
        --out evaluation/results/e2a_adapter.json --save-model models/karolin_adapter_v0.pt
```
Si E1 est en ERROR : `kaggle kernels output …` puis lire `e1_log.jsonl` / le journal du noyau.

## Aucune performance n'est revendiquée à ce stade
Les seuls chiffres publiés sont des comptages de corpus. Voir `registers/TASKS.md` pour les statuts.
