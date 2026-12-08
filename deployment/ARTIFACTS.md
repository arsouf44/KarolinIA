# Artefacts : emplacement et récupération

| Artefact | Où | Comment le récupérer / le reconstruire |
|---|---|---|
| Code, schéma, manifestes, partitions, résultats d'évaluation | ce dépôt (public) | `git clone` (git ≥ 2.42, dépôt SHA-256) |
| Mémoire exacte `knowledge/karolin.db` | régénérable (gitignorée) | `python3 -m karolin.kb.build` (déterministe depuis l'instantané versionné) |
| Plongements E1 (`emb_*.npy`) | sorties du noyau Kaggle `arsenegomez/karolin-e1-embeddings` | `kaggle kernels output …` ; publication HF privée prévue (P1) |
| Index de similarité `knowledge/index/<clé>/` | construit depuis les plongements | `run_e2a.py --save-model` puis construction d'index (📐) |
| Poids KAROLIN-Adapter (E2a, seul composant appris retenu) | `models/karolin_adapter_v0.pt` (17,9 Mo, non versionné) | produits par E2a ; sha256 dans `registers/ARTIFACTS_MANIFEST.md` ; **non publié** (ni Hugging Face ni jeu Kaggle) |
| Images | bucket R2 `karolin-images` (lecture seule) | URL publique + MD5 = ETag (manifeste) |
| Adaptateur L1 (Qwen3-8B, LoRA r = 32) | `models/l1_text_qlora_v1/` (non versionné) ; jeu Kaggle privé `arsenegomez/karolin-l1-adapter-v1` | sortie de `arsenegomez/karolin-l1-text-qlora` v1 ; paquet : `python kaggle/l1_reload/package.py --adapter models/l1_text_qlora_v1/l1_adapter --results models/l1_text_qlora_v1/l1_results.json --out data/kaggle_inputs/karolin-l1-adapter-v1` ; empreintes dans `ADAPTER_MANIFEST.json` et `registers/ARTIFACTS_MANIFEST.md` |
| Test de rechargement de L1 | noyau Kaggle **CPU** `arsenegomez/karolin-l1-reload-test` (aucun quota d'accélérateur) | contrôle SHA-256, base Qwen3-8B bf16 + adaptateur, mêmes sondes que l'entraînement, comparaison aux sorties GPU consignées → `l1_reload_results.json` |
| L2 de service (int8, LoRA fusionné) | **n'existe pas encore** (L2 non entraîné ; v1 retiré de la file le 2026-12-07 pour défauts, v3 en préparation) ; à produire : dossier `l2_int8/` de la sortie du noyau CPU `arsenegomez/karolin-l2-reload-test` (≈ 9 Go) | après L2 : `make_adapter_dataset.py` → jeu privé `karolin-l2-adapter-v1` → `preflight push kaggle/l2_reload` → `kaggle kernels output` ; ou localement `python -m karolin.inference.int8 build <base> <sortie> --lora l2_lora.weights.lora.h5` (`--hf-repo Qwen/Qwen3-8B` pour télécharger la base fragment par fragment) ; empreintes dans `QUANT_MANIFEST.json` |
| Corpus texte v1 (pondéré) | `data/training/text_v1/` (non versionné) | `python -m karolin.training.relevance` puis `python -m karolin.training.text_corpus --out data/training/text_v1 --near-dups research/training/near_duplicates.jsonl --relevance data/training/relevance_pages.jsonl --tokenizer Qwen/Qwen3-8B` |

Règle : tout artefact publié est accompagné de son sha256, de la commande qui l'a produit et du
commit du code.

## Sauvegarde des données lourdes (2026-12-08)

Les données non versionnées du conteneur de travail sont sauvegardées en 5 jeux Kaggle **privés**, chacun avec
`MANIFEST_SHA256.txt` : `arsenegomez/karolin-backup-knowledge-db` (`knowledge/`), `-sem-index` (`data/knowledge/`),
`-models` (`models/`), `-data` (`data/training`, `data/htr`, `data/acts`, `data/cache`, `data/kaggle_inputs`),
`-literature` (`data/literature/`, textes non redistribuables : privé uniquement ; `_quarantaine/hal` exclu de tout
entraînement, D-013). Restauration : `kaggle datasets download arsenegomez/karolin-backup-<nom> -p <dossier> --unzip`
puis `sha256sum -c MANIFEST_SHA256.txt`.
