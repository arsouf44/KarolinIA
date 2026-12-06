# Journal de calcul

Toute consommation de quota est consignée ici (date, noyau, accélérateur, durée mesurée, objet, résultat).

| Date | Environnement | Accélérateur | Durée | Objet | Résultat / lien |
|---|---|---|---|---|---|
| 2026-12-06 | Claude Code (conteneur) | CPU | ~2 min | Inventaire R2 (API Cloudflare, GET) | `data/manifests/r2_objects.jsonl` : 7 033 objets, 131,67 Go |
| 2026-12-06 | Kaggle `arsenegomez/karolin-e1-embeddings` | GPU T4×2 | en cours (soumis ~14:13 UTC) | E1 : plongements DINOv2-L, DINOv3-L/H+/7B, SigLIP2, HOG | à consigner à la fin |

Quota réel (API `GetAcceleratorQuotaStatistics`, 2026-12-06 14:40 UTC) : GPU 6 h/semaine (0,43 h
consommées par E1 à ce moment), TPU 20 h/semaine (0 h), renouvellement 2026-12-12.
