# AGENTS.md — Instructions permanentes de KAROLIN UNIVERSALIS

Ce fichier est le point d'entrée de tout agent (Claude Code, Codex, autre) qui reprend le projet.
Lire ensuite, dans l'ordre : `OBJECTIF.md` (objectif mis au clair et chemin), `PROJECT_STATE.md` (état réel), `registers/TASKS.md` (tâches),
`ARCHITECTURE.md`, `DECISIONS.md`. Le cahier des charges intégral et faisant foi est
`docs/CAHIER_DES_CHARGES.md` : toutes ses exigences restent en vigueur.

## Mandat (résumé fidèle — le cahier prévaut)
- Construire, entraîner, évaluer et livrer **le modèle** KAROLIN UNIVERSALIS : intelligence
  scientifique spécialisée (actes royaux, sceaux, monogrammes, chancelleries, de l'époque
  mérovingienne à la mort de Jean II en 1364).
- **Ne pas rédiger** l'étude de 5 000 à 6 000 pages (ni plan, ni chapitres) : c'est une mission
  ultérieure. Confirmé par le commanditaire le 2026-12-06.
- Tout part de zéro dans ce dépôt (`arsouf44/KarolinIA`) ; les anciens travaux Codex sont écartés
  par décision du commanditaire. Le modèle final entraîné doit être livré depuis ce dépôt.

## Règles absolues
1. **Cloudflare : lecture seule stricte.** Aucune écriture, suppression, modification de bucket,
   de Pages ou de configuration. Tout accès API passe par `src/karolin/sources/readonly_http.py`,
   qui refuse toute méthode autre que GET/HEAD.
2. **Secrets** : jamais dans Git, les journaux, les notebooks, la mémoire. Ils vivent dans
   `~/.config/karolin/secrets.env` (hors dépôt) ou dans les secrets d'environnement. Voir
   `deployment/SECRETS.md`. Le dépôt est **public**.
3. **Aucun coût** : pas d'API payante, pas de location de calcul, pas de facturation.
   Quotas Kaggle respectés, jamais contournés.
4. **Aucune simulation** : pas d'entraînement simulé, pas de métrique inventée, pas de référence
   fabriquée, pas de découverte revendiquée sans vérification. Tout chiffre publié renvoie à un
   journal d'expérience (`experiments/`) ou à un fichier de résultats (`evaluation/results/`).
5. **Épistémologie** : distinguer observation directe / information éditoriale / archivistique /
   résultat expérimental / fait documenté / interprétation / inférence / hypothèse /
   reconstruction / inconnu (`src/karolin/epistemic/`). Une restauration ou super-résolution
   d'image n'est jamais une observation.
6. **Images** : conserver la définition maximale ; toute observation porte des coordonnées dans
   le repère de l'image originale (master PNG/JPEG R2) ; tout dérivé enregistre recadrage,
   échelle, transformation, modèle, version.
7. **Partitions** : jamais de fuite entre entraînement et test ; découpage par acte (et par
   matrice pour les sceaux) ; les recadrages d'un même acte ne sont pas des documents indépendants.
8. **GPU/TPU seulement quand tout est prêt** (consigne du commanditaire, 2026-12-06) : aucun
   noyau à accélérateur n'est lancé tant que le code n'a pas réussi son test CPU ET que les
   données (images prétraitées, poids, roues pip) ne sont pas préparées et montées
   (`kernel_sources`). Acquisition et prétraitement : noyaux Kaggle **CPU** (sans quota) ou
   conteneur. Soumission d'un noyau à accélérateur UNIQUEMENT via
   `python -m karolin.compute.preflight push kaggle/<noyau>` (refuse si non prêt, internet
   ouvert sans justification, ou quota insuffisant). Quota réel du compte (API, 2026-12-06) :
   **TPU 20 h/semaine ; GPU : l'API dit 6 h, la page du compte 30 h** (écart du 2026-12-08 : le total déclaré `KAROLIN_GPU_TOTAL_H` n'est admis qu'avec points de contrôle ≤ 30 min et reprise ; `python -m karolin.compute.preflight quota`).
9. Les 120 Go d'images, les grands checkpoints et les index lourds ne vont pas dans Git :
   manifestes + empreintes + stockage Hugging Face (`deployment/ARTIFACTS.md`).

## Navigation
| Chemin | Contenu |
|---|---|
| `docs/CAHIER_DES_CHARGES.md` | cahier des charges intégral (faisant foi) |
| `PROJECT_STATE.md` | état réel, point de reprise exact, prochaine commande utile |
| `RESEARCH_PLAN.md` / `ARCHITECTURE.md` / `DECISIONS.md` | programme, architecture, décisions motivées |
| `registers/` | tâches, accès bloqués, droits, questions/découvertes, journal de calcul, manifeste des artefacts |
| `data/sources/` | instantanés versionnés des sources (site Karolin…) |
| `data/manifests/` | inventaire R2, manifeste des images, empreintes |
| `data/schemas/` | schémas documentaires (JSON Schema / SQL) |
| `src/karolin/` | implémentation (sources, kb, vision, epistemic, engine, integration) |
| `kaggle/` | noyaux Kaggle autonomes (un dossier par noyau) |
| `experiments/` | journaux d'expériences réelles |
| `evaluation/` | protocoles, partitions, résultats |
| `knowledge/` | mémoire scientifique (base reconstruite par script) |
| `integration/` | serveur MCP et CLI pour Claude |
| `models/` | configurations, cartes de modèle, petits poids livrés (poids hors dépôt, empreintes au manifeste) |
| `training/` | entraînements (les noyaux réels sont dans `kaggle/`, les jeux dans `data/training/`, hors dépôt) |
| `deployment/` | carte du modèle (`MODEL_CARD.md`), artefacts et récupération (`ARTIFACTS.md`), secrets (`SECRETS.md`) |
| `research/ai/` | recherche en IA : comparaison écrite des architectures candidates (`ARCHITECTURES_CANDIDATES.md`) |
| `research/history/` | méthodologie historique effectivement appliquée (statuts épistémiques, contexte des formules, dossiers) |
| `research/bibliography/` | bibliographie et couverture documentaire |
| `benchmarks/cases/` | format des cas d'évaluation et renvoi aux jeux de vérité existants (`evaluation/`) |
| `data/annotations/` | inventaire des annotations scientifiques réelles et de leur emplacement |
| `knowledge/ontology/` | ontologie dérivée du schéma réel de la mémoire (`ontology.json`) |
| `tests/` | tests automatisés |

Les nombres d'outils MCP et de tests cités dans la documentation sont générés : `python -m karolin.docs_sync`
(vérification : `--check`, et `tests/test_docs_sync.py`). Ne pas les écrire à la main.

## Méthode de travail
- À chaque étape significative : mettre à jour `PROJECT_STATE.md`, `registers/TASKS.md`,
  `registers/COMPUTE_LOG.md` (si calcul consommé) et `DECISIONS.md` (si décision).
- Statuts de tâche : `à faire`, `en cours`, `exécutée`, `vérifiée`, `bloquée`.
- Commits fréquents sur la branche de développement ; pousser avant toute fin de session.
- Question directrice : « cette opération augmente-t-elle réellement notre capacité à connaître,
  comprendre, expliquer ou découvrir quelque chose de vrai ? »
