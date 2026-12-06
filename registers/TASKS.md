# Registre des tâches et dépendances

Statuts : `à faire` · `en cours` · `exécutée` · `vérifiée` · `bloquée`.
Chaque tâche a des critères d'acceptation ; « vérifiée » exige une preuve (fichier, test, mesure).

| ID | Tâche | Dépend de | Critères d'acceptation | Statut |
|---|---|---|---|---|
| A1 | Audit environnement (CPU/GPU, réseau, accès) | — | `registers/BLOCKED_ACCESS.md` à jour | vérifiée |
| A2 | Vérifier jetons Kaggle/HF/Cloudflare (lecture) | — | appels authentifiés réussis | vérifiée |
| A3 | Infrastructure persistante (AGENTS, registres, cahier) | — | fichiers présents, poussés | vérifiée |
| D1 | Instantané versionné du site Karolin | A1 | MANIFEST sha256, JSON normalisé | vérifiée |
| D2 | Inventaire R2 lecture seule | A2 | 7 033 objets, 131,67 Go, jsonl | vérifiée |
| D3 | Manifeste images (MD5, droits, statuts) | D1, D2 | 4 223 apparitions / 4 153 photos ; anomalies listées | vérifiée |
| D4 | Mémoire exacte SQLite+FTS5 | D3 | tests `tests/test_api.py` verts | vérifiée |
| D5 | Politique master JPEG (PNG = décodage) | D3 | comparaison pixel sur échantillon | vérifiée (5 paires) |
| D6 | Acquisition littérature HAL (licences via API) | D4 | registre de couverture + textes acquis | à faire |
| D7 | Acquisition littérature Persée (conditions d'usage) | D4 | idem ; statut E par document | à faire |
| D8 | Alignement transcriptions/éditions (MGH, CARo, Tardif) | D4 | jeu aligné ligne ↔ image | à faire |
| E0 | Protocole d'évaluation + partitions sans fuite | D4 | `evaluation/PROTOCOL.md`, tests partitions | vérifiée |
| E1 | Kaggle : matériel + plongements multi-fondations + HOG | E0 | sorties récupérées, débits mesurés | en cours |
| E1e | Évaluation des baselines (T1–T5) | E1 | `evaluation/results/e1_baselines.json` | à faire |
| E2a | KAROLIN-Adapter (projection multi-tâche) — CV groupée | E1 | gain mesuré vs gelé, même protocole | à faire |
| E2b | LoRA de la meilleure fondation (Kaggle) | E2a | gain mesuré vs E2a | à faire |
| E3 | Reconnaissance ouverte conforme | E2a | couverture empirique ≥ niveau visé | à faire |
| E4 | Appariement local géométrique (sceaux/monogrammes) | E1 | preuve localisée sur paires connues | à faire |
| E5 | HTR (CATMuS/CREMMA) évalué puis affiné | D8 | CER mesuré | à faire |
| K1 | Vérificateur déterministe V1–V6 | D4 | tests adversariaux verts | vérifiée |
| I1 | API + CLI | D4 | tests verts | vérifiée |
| I2 | Serveur MCP | I1 | appel réel par client MCP | vérifiée |
| R1 | Moteur explicatif : schéma de dossier + 1er dossier pilote (P4 recognitions) | D4, D8 | dossier vérifié par K1 | à faire |
| P1 | Publication des artefacts (HF) + récupération reproductible | E2a | `deployment/ARTIFACTS.md`, test de rechargement | à faire |
