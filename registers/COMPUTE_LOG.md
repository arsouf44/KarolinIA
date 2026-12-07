# Journal de calcul

Toute consommation de quota est consignée ici (date, noyau, accélérateur, durée mesurée, objet, résultat).

| Date | Environnement | Accélérateur | Durée | Objet | Résultat / lien |
|---|---|---|---|---|---|
| 2026-12-06 | Claude Code (conteneur) | CPU | ~2 min | Inventaire R2 (API Cloudflare, GET) | `data/manifests/r2_objects.jsonl` : 7 033 objets, 131,67 Go |
| 2026-12-06 | Kaggle `arsenegomez/karolin-e1-embeddings` | GPU T4×2 | 0,8 h (quota) | E1 : plongements DINOv2-L, DINOv3-L/H+/7B, SigLIP2, HOG | ERREUR après dinov3Hp (processus tué, probablement mémoire) ; dinov3L non fini en fp16 ; plongements dinov2L, dinov3Hp, siglip2 récupérés (`experiments/e1_output/`) ; 163 images calculées sans correction EXIF |
| 2026-12-06 | Kaggle `arsenegomez/karolin-d0-images` v2 | CPU | — (CPU) | D0 : pyramide d'images avec correction EXIF, contrôle MD5/taille | COMPLETE ; READY.json ready=true : 4 142 photographies, 0 erreur, 172 corrections EXIF, manifeste bf2f3419… |
| 2026-12-06 | Claude Code (conteneur) | CPU | ~1 h | E2a : KAROLIN-Adapter v0 sur plongements dinov3Hp (CV groupée 5 plis) | `evaluation/results/e2a_adapter_dinov3Hp.json` |
| 2026-12-06 | Claude Code (conteneur) | CPU | 4 × ~4 min | Tests fumée L1 (Qwen3-0.6B, CPU) sur chaque version du code | chaîne complète validée (avant/après, CPT, SFT, adaptateur) ; aucun accélérateur |
| 2026-12-06/07 | Kaggle `arsenegomez/karolin-l1-text-qlora` v1 | GPU T4 (un seul) | 2,44 h (8 790 s ; budget 2,5 h) | L1 : Qwen3-8B QLoRA, CPT + SFT, mesure avant/après | COMPLETE. CPT 117 pas, 958 464 jetons (1 786 segments sur 60 950, ≈ 3 % du corpus v0) à 161 jetons/s ; SFT 185 pas ; aucun gradient non fini. Résultats : `evaluation/results/l1_text_qlora.json` ; adaptateur LoRA (349 Mo) hors dépôt, empreinte dans ARTIFACTS_MANIFEST |
| 2026-12-07 | Kaggle `arsenegomez/karolin-e2b-lora` v1 | GPU T4 | 0,22 h (13 min) | E2b : LoRA DINOv3-H+ (pli 0 tenu à l'écart) | ERROR après l'adaptateur E2a, au premier pas LoRA : cible d'InfoNCE créée sur CPU (`adapter.instance_infonce`). Défaut du code, invisible au test CPU. Corrigé (commit 523ed37), test sur l'appareil meta (`tests/test_vision_device.py`), test fumée refait avec la perte d'instance exercée |
| 2026-12-07 | Claude Code (conteneur) | CPU | 2 × ~1 min | Tests fumée E2b (vit_small, 120 images avec paires détail-recto) | perte d'instance calculée (6 pas) ; chaîne complète jusqu'à la sauvegarde |
| 2026-12-07 | Kaggle `arsenegomez/karolin-e2b-lora` v2 | GPU T4 ×2 | 1,08 h (3 885 s) | E2b relancé sur le code corrigé | COMPLETE (4 époques, arrêt au budget). LoRA > gelé (sceau +11,5 pts, document +9,6, datation −10,3 ans) mais < adaptateur E2a (document −14,6 pts, détail→recto R@1 −19,5). Adaptateur E2a conservé. `evaluation/results/e2b_lora.json` |
| 2026-12-07 | Kaggle `arsenegomez/karolin-l1-reload-test` v1 | CPU (aucun quota) | < 1 min | Rechargement de L1 dans un conteneur propre | ERROR au chargement de PEFT : torchao 0.10 de l'image CPU refusé par PEFT. Contrôles SHA-256 des 5 fichiers et tirage des sondes reproduits avant l'erreur |
| 2026-12-07 | Kaggle `arsenegomez/karolin-l1-reload-test` v2 | CPU (aucun quota) | 0,51 h | Idem, torchao déclaré absent | COMPLETE : 5 SHA-256 conformes, tirage reproduit, 87 293 952 paramètres LoRA chargés ; 6/10 réponses identiques au GPU ; 48 sondes : exactitude 41,2 %, abstention 71,4 % (base bf16 ≠ base NF4 de l'entraînement). `evaluation/results/l1_reload.json` |
| 2026-12-07 | Claude Code (conteneur) | CPU, 8 appareils simulés | 4 × ~1 min | Tests fumée L2-TPU (Qwen3-0.6B, maillage 2×4) | deux saturations mémoire. Cause : facteurs LoRA répliqués, d'où une correction A·B entière par appareil. Corrigé en les répartissant comme leur poids. Perte 4,71 → 3,71 sur 4 pas |
| 2026-12-07 | Kaggle `arsenegomez/karolin-l2-tpu` v1 | TPU v5e-8 | 0 h (jamais exécuté) | Première mesure TPU : Qwen3-8B + LoRA (7 projections) réparti 2×4, corpus v1 pondéré, 40 pas chronométrés | soumis 08:16 après préflight PRÊT ; resté en file d'attente TPU Kaggle jusqu'à 18:37 (aucune sortie) ; **supprimé** à 18:37 sur ordre du commanditaire (« relance le TPU, entraîne ») pour libérer la file : le débit est mesuré par L2 lui-même (`tok_per_s`) |
| 2026-12-07 | Kaggle `arsenegomez/karolin-l2-train` v1 | TPU v5e-8 | budget 3,0 h (délai max Kaggle 18 900 s) | L2 : Qwen3-8B + LoRA r = 32 réparti 2×4 ; mesure avant (400 questions, 7 formes), CPT pondéré (corpus v1 nettoyé au chargement), SFT lecture fidèle v2, mesure après, LoRA enregistrée ; repli mémoire automatique | soumis 18:38 après préflight PRÊT (commit 7af9622, quota TPU 20 h) ; en attente de TPU |

| 2026-12-07 | Claude Code (conteneur) | CPU | ~40 min | HTR : Kraken CATMuS Medieval 1.6 sur CATMuS latin ≤ XIVe s. (dev 345 + test 855 lignes) | test : CER 3,11 % (chartes 3,78 %) ; `evaluation/results/htr_catmus.json` |
| 2026-12-07 | Kaggle `arsenegomez/karolin-htr-trocr-eval` v1 | CPU (aucun quota) | ~2 h 03 | Comparaison TrOCR (4 moteurs) sur CATMuS | terminé : CER test 0,31–0,41 contre Kraken 0,030 sur les mêmes 458 lignes ; TrOCR écarté (`evaluation/results/htr_catmus.json`) |
| 2026-12-07 | Claude Code (conteneur) | CPU | ~10 min | OCR du dépôt du commanditaire (Crystal clear EN, 22 feuillets) | lisibilité 0,994 ; D-024 |
| 2026-12-07 | Claude Code (conteneur) | CPU | 3 × ~4 min | Passe sur toute la littérature (`karolin.knowledge.scan`), atlas, fouille, antériorités | D-025 ; tables `lit_*`, `pattern_candidate` |
| 2026-12-07 | Kaggle `arsenegomez/karolin-semantic-index-s0` et `-s1` v1 | CPU (aucun quota) | en cours (≤ 10,5 h chacun) | Index sémantique multilingue (e5-base) du corpus v1, deux fragments | soumis après test fumée local |
| 2026-12-07 | Claude Code (conteneur) | CPU, 2 appareils simulés | ~10 + 15 + 2 min | Tests fumée L2 v2 (Qwen3-0.6B) : jeu `grounded_sft_v2`, repli mémoire (saturation simulée), noyau de rechargement | chaîne complète sur les 7 formes ; repli : génération 2→1 et micro-lot 2→1 consignés ; rechargement : 12/12 identiques à KerasHub, int8 10/13 ; audits des jeux (v1, v2) : quelques minutes CPU |
| 2026-12-07 | Claude Code (conteneur, 15 Go, 4 cœurs) | CPU | ~15 min | Service int8 de L2 : Qwen3-0.6B + LoRA de test, puis Qwen3-8B de base (téléchargé fragment par fragment, effacé après mesure) | 0.6B : 23/24 réponses gloutonnes identiques au bf16 ; 8B : construction 111 s, 8,8 Go, chargement ~7 s, mémoire max 9,9 Go, 8 questions en 173 s ; barrière : 8/8 sorties du modèle non entraîné rejetées |

Quota réel (API `GetAcceleratorQuotaStatistics`, 2026-12-06 19:40 UTC, avant L1) : GPU 6 h/semaine (0,8 h
consommées par E1), TPU 20 h/semaine (0 h), renouvellement 2026-12-12. Le 2026-12-07 avant E2b v2 :
GPU 3,47 h consommées, 2,53 h restantes ; TPU 0 h consommée. Après E2b v2 : GPU 4,55 h consommées, 1,45 h restantes.

Débit mesuré de L1 (Qwen3-8B 4 bits, LoRA r = 32, séquences de 1 024, un T4) : 161 jetons/s en CPT,
140 en SFT. À ce débit, une passe sur la partition d'entraînement du corpus v0 (1,68 × 10⁸ jetons
Qwen3, manifeste `research/training/text_v0_manifest.json`) demanderait environ 290 h de T4, soit
près de 50 semaines de quota GPU à 6 h par semaine. Le CPT intégral ne passe donc ni par ce modèle
ni par ce matériel. Pistes : TPU (20 h/semaine), modèle plus petit pour le CPT, et corpus pondéré
par pertinence (v1), où le cœur du domaine passe d'abord.
| 2026-12-07 | Kaggle `arsenegomez/karolin-l2-train` v1 (L2 v3) | TPU v5e-8 | budget 8,0 h (délai max 45 900 s ; session Kaggle ≤ 9 h) | L2 v3 : Qwen3-8B post-entraîné + LoRA r = 32, gabarit de conversation, mesures avant / mi-parcours / après (17 formes, perplexité par palier), CPT pondéré nettoyé, SFT `karolin-grounded-sft-v3`, LR montée + cosinus, accumulation, points de contrôle 30 min | soumis 23:25 après préflight PRÊT (commit d491b07, quota 20 h) ; la soumission v1 de 18:38 (défauts de l'audit) avait été retirée de la file à 18:40 sans rien consommer |
