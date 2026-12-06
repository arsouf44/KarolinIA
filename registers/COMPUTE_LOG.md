# Journal de calcul

Toute consommation de quota est consignée ici (date, noyau, accélérateur, durée mesurée, objet, résultat).

| Date | Environnement | Accélérateur | Durée | Objet | Résultat / lien |
|---|---|---|---|---|---|
| 2026-12-06 | Claude Code (conteneur) | CPU | ~2 min | Inventaire R2 (API Cloudflare, GET) | `data/manifests/r2_objects.jsonl` : 7 033 objets, 131,67 Go |
| 2026-12-06 | Kaggle `arsenegomez/karolin-e1-embeddings` | GPU T4×2 | 0,8 h (quota) | E1 : plongements DINOv2-L, DINOv3-L/H+/7B, SigLIP2, HOG | ERREUR après dinov3Hp (processus tué, probablement mémoire) ; dinov3L non fini en fp16 ; plongements dinov2L, dinov3Hp, siglip2 récupérés (`experiments/e1_output/`) ; 163 images calculées sans correction EXIF |
| 2026-12-06 | Kaggle `arsenegomez/karolin-d0-images` v2 | CPU | — (CPU) | D0 : pyramide d'images avec correction EXIF, contrôle MD5/taille | COMPLETE ; READY.json ready=true : 4 142 photographies, 0 erreur, 172 corrections EXIF, manifeste bf2f3419… |
| 2026-12-06 | Claude Code (conteneur) | CPU | ~1 h | E2a : KAROLIN-Adapter v0 sur plongements dinov3Hp (CV groupée 5 plis) | `evaluation/results/e2a_adapter_dinov3Hp.json` |
| 2026-12-06 | Claude Code (conteneur) | CPU | 4 × ~4 min | Tests fumée L1 (Qwen3-0.6B, CPU) sur chaque version du code | chaîne complète validée (avant/après, CPT, SFT, adaptateur) ; aucun accélérateur |
| 2026-12-06 | Kaggle `arsenegomez/karolin-l1-text-qlora` v1 | GPU T4 (un seul) | estimé 2,7 h (budget 2,5 h, délai max 4,05 h) | L1 : Qwen3-8B QLoRA, CPT + SFT, mesure avant/après | soumis après préflight PRÊT (quota restant 5,2 h) ; QUEUED à 20:46 UTC, aucun résultat |
| 2026-12-06 | Kaggle `arsenegomez/karolin-e2b-lora` v1 | GPU T4 | estimé 1,3 h | E2b : LoRA DINOv3-H+ (pli 0 tenu à l'écart), gelé vs adaptateur vs LoRA | soumis à 19:53 UTC après préflight PRÊT ; QUEUED à 20:46, aucun résultat |

Quota réel (API `GetAcceleratorQuotaStatistics`, 2026-12-06 19:40 UTC, avant L1) : GPU 6 h/semaine (0,8 h
consommées par E1), TPU 20 h/semaine (0 h), renouvellement 2026-12-12.
