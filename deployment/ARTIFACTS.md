# Artefacts : emplacement et récupération

| Artefact | Où | Comment le récupérer / le reconstruire |
|---|---|---|
| Code, schéma, manifestes, partitions, résultats d'évaluation | ce dépôt (public) | `git clone` (git ≥ 2.42, dépôt SHA-256) |
| Mémoire exacte `knowledge/karolin.db` | régénérable (gitignorée) | `python3 -m karolin.kb.build` (déterministe depuis l'instantané versionné) |
| Plongements E1 (`emb_*.npy`) | sorties du noyau Kaggle `arsenegomez/karolin-e1-embeddings` | `kaggle kernels output …` ; publication HF privée prévue (P1) |
| Index de similarité `knowledge/index/<clé>/` | construit depuis les plongements | `run_e2a.py --save-model` puis construction d'index (📐) |
| Poids KAROLIN-Adapter | `models/` (petits poids, < 10 Mo) | produits par E2a ; sha256 dans `registers/ARTIFACTS_MANIFEST.md` |
| Images | bucket R2 `karolin-images` (lecture seule) | URL publique + MD5 = ETag (manifeste) |

Règle : tout artefact publié est accompagné de son sha256, de la commande qui l'a produit et du
commit du code.
