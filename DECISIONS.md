# DÉCISIONS (journal motivé)

Format : identifiant — date — décision — motif / preuve — conséquences.

**D-001 — 2026-12-06 — Périmètre : le modèle seul.** Le cahier (« LIMITE ABSOLUE DU MANDAT ») et le
commanditaire (réponse Q1) excluent la rédaction de l'étude. Aucun budget n'y est consacré.

**D-002 — 2026-12-06 — Repartir de zéro dans `arsouf44/KarolinIA`.** Décision du commanditaire (Q2) :
les travaux Codex sont écartés ; les noyaux Kaggle préexistants (`karolinai`, `karolin-tpu-diagnostic…`)
ne sont pas réutilisés.

**D-003 — 2026-12-06 — Master de traitement = JPEG d'origine ; PNG = décodage sans perte.**
Preuve : les notices (champ `phl`) l'indiquent pour plusieurs fonds ; vérification empirique sur
5 paires tirées au hasard : 4 identiques au pixel, 1 à ±4 niveaux (différence d'IDCT entre
décodeurs) ; MD5 des 10 fichiers conformes aux ETag R2. Conséquence : 17,2 Go à traiter au lieu de
79 Go, sans perte d'information ; les 158 images sans JPEG sont traitées en PNG.

**D-004 — 2026-12-06 — Cloudflare en lecture seule par construction.** Client HTTP unique refusant
toute méthode ≠ GET/HEAD (test `tests/test_readonly.py`) ; inventaire par l'API REST
(`/r2/buckets/.../objects`, GET), images lues sur l'URL publique r2.dev.

**D-005 — 2026-12-06 — Dépôt git au format SHA-256.** Le dépôt GitHub distant est en SHA-256
(annonce `object-format=sha256`) ; le push depuis un dépôt SHA-1 échoue. Dépôt local réinitialisé
en SHA-256 (aucune perte : le distant était vide). Tout clone doit utiliser git ≥ 2.42.

**D-006 — 2026-12-06 — Unité d'indépendance = groupe de témoins reliés par photographie commune.**
Preuve : 61 photographies sont partagées par 131 apparitions (feuillets BnF portant plusieurs actes).
Sans regroupement, une même photographie pourrait être requête et référence → fuite. Union-find
dans `evaluation/tasks.py` et `run_e2a.py` ; test `test_no_group_split_across_folds…`.

**D-007 — 2026-12-06 — Photographies Kornbluth exclues de l'entraînement par défaut.** Droit
d'auteur d'un photographe ; drapeau `trainable=False`, utilisables comme requêtes d'évaluation.
Question Q3 posée au commanditaire.

**D-008 — 2026-12-06 — Fondations DINOv3 via les miroirs timm.** Les dépôts `facebook/dinov3-*`
exigent une acceptation manuelle (HTTP 403 pour le compte) ; les miroirs `timm/*dinov3*` sont
publiés sans barrière sous la même licence DINOv3, dont les conditions s'appliquent au projet
(usage de recherche, attribution, interdictions de la licence). À reconsidérer si le
commanditaire obtient l'accès aux dépôts officiels.

**D-009 — 2026-12-06 — Évaluation par kNN « leave-one-group-out » + sondes linéaires groupées.**
Motif : petit corpus (≈ 350 témoins scellés) ; le kNN mesure directement la qualité de la mémoire
visuelle sans réglage et sans fuite ; les sondes linéaires mesurent l'information linéairement
accessible. Les deux sont rapportés avec IC bootstrap sur les groupes.

**D-010 — 2026-12-06 — GPU/TPU uniquement quand modèle ET données sont prêts.** Consigne du
commanditaire après le lancement d'E1, qui acquérait les images pendant la session GPU. Constat
API : quota GPU réel = 6 h/semaine (et non 30 h), TPU = 20 h/semaine. E1 n'est pas interrompu
(décision du commanditaire : l'acquisition est déjà passée, l'arrêt perdrait davantage). À partir
de maintenant : préparation des données sur CPU (noyau `karolin-d0-images`, sortie montée par les
noyaux GPU), internet coupé dans les noyaux GPU/TPU, contrôle `karolin.compute.preflight`
obligatoire avant toute soumission.

**D-011 — 2026-12-06 — Respect des robots.txt pour la littérature.** www.persee.fr (exploration
refusée aux robots génériques) et www.dmgh.de (refus explicite de ClaudeBot/anthropic-ai) ne sont
pas collectés automatiquement, même lorsque la licence des documents le permettrait (Persée :
CC BY-NC-SA 3.0 FR). Accès via autorisation de l'éditeur ou dépôt manuel par le commanditaire.
