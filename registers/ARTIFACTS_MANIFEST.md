# Manifeste des modèles, checkpoints, index et données

| Artefact | Version | Emplacement | Taille | SHA-256 | Produit par | Statut |
|---|---|---|---|---|---|---|
| Instantané site Karolin | 2026-12-06 | `data/sources/karolin_site/2026-12-06/` | 9,3 Mo | `MANIFEST.json` | `karolin.sources.karolin_site` | vérifié |
| Inventaire R2 | 2026-12-06 | `data/manifests/r2_objects.jsonl` | — | ETag par objet | `karolin.sources.r2_inventory` | vérifié |
| Manifeste images | 2026-12-06 | `data/manifests/images.jsonl` | — | — | `karolin.manifest` | vérifié |
| KAROLIN-Adapter v0 (vision, E2a) | 2026-12-06 | `models/karolin_adapter_v0.pt` (non versionné) | 17,9 Mo | `a7e2e27b106a895c832fcfffa05517650c8c81600f3566d5f91b893d4abe9dbf` | `karolin.vision.adapter` (CV groupée) | vérifié localement ; **non publié** (HF : 0 dépôt) |
| Résultats E1 (baselines vision) | 2026-12-06 | `evaluation/results/e1_baselines.json` | 10,7 ko | `cc11eed855128996e2f32bf0a32dbe12afbe0657d837fd4f24bda4b67dca3d9e` | `karolin.evaluation.visual_eval` | versionné |
| Résultats E2a | 2026-12-06 | `evaluation/results/e2a_adapter_dinov3Hp.json` | 2,5 ko | `93f4495377cf8fda943bcbcbcaca1881915f432363d5ea033f7ab271ad1051a4` | `karolin.vision.adapter` | versionné |
| Corpus texte v0 | 2026-12-06 | `data/training/text_v0/` (non versionné) ; jeu Kaggle privé `arsenegomez/karolin-text-v0` | train 481 Mo | train `5b4ca589…`, val `e1107556…`, test `629971f3…` (manifeste `research/training/text_v0_manifest.json`) | `karolin.training.text_corpus` | vérifié (sha256 au manifeste) |
| Quasi-doublons entre publications | 2026-12-06 | `research/training/near_duplicates.jsonl` | — | `7d23622eb468552f96ab91006b4048e005d3032143e5376bea37e071c35d08bb` | `karolin.training.near_dups` | versionné |
| Dossier P4 recognitions v1 | 2026-12-06 | `research/dossiers/P4_recognitions/v1.json` | — | `dd1f6f93ccbf793d527de73d86afe858b65b092f26b22b32ee24182f91581e1c` | `karolin.engine.dossier` | versionné ; **erreur connue** (citation éditoriale présentée comme formule) → v2 |
