# Journal de calcul

Toute consommation de quota est consignée ici (date, noyau, accélérateur, durée mesurée, objet, résultat).

| Date | Environnement | Accélérateur | Durée | Objet | Résultat / lien |
|---|---|---|---|---|---|
| 2026-12-06 | Claude Code (conteneur) | CPU | ~2 min | Inventaire R2 (API Cloudflare, GET) | `data/manifests/r2_objects.jsonl` : 7 033 objets, 131,67 Go |
| 2026-12-06 | Kaggle `arsenegomez/karolin-e1-embeddings` | GPU T4×2 | 0,8 h (quota) | E1 : plongements DINOv2-L, DINOv3-L/H+/7B, SigLIP2, HOG | ERREUR après dinov3Hp (processus tué, probablement mémoire) ; dinov3L non fini en fp16 ; plongements dinov2L, dinov3Hp, siglip2 récupérés (`experiments/e1_output/`) ; 163 images calculées sans correction EXIF |
| 2026-12-06 | Kaggle `arsenegomez/karolin-d0-images` v2 | CPU | en cours | D0 : pyramide d'images avec correction EXIF, contrôle MD5/taille | à consigner (READY.json) |
| 2026-12-06 | Claude Code (conteneur) | CPU | ~1 h | E2a : KAROLIN-Adapter v0 sur plongements dinov3Hp (CV groupée 5 plis) | `evaluation/results/e2a_adapter_dinov3Hp.json` |
| 2026-12-06 | Claude Code (conteneur) | CPU | quelques min | Test fumée L1 (Qwen3-0.6B, CPU) | `kaggle/l1_text/` ; aucun accélérateur |

Quota réel (API `GetAcceleratorQuotaStatistics`, 2026-12-06 14:40 UTC) : GPU 6 h/semaine (0,43 h
consommées par E1 à ce moment), TPU 20 h/semaine (0 h), renouvellement 2026-12-12.
