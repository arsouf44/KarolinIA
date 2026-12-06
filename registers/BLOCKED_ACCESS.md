# Registre des accès bloqués ou restreints

| Date | Ressource | Constat | Action minimale requise | Statut |
|---|---|---|---|---|
| 2026-12-06 | gallica.bnf.fr | HTTP 403 depuis l'environnement Claude (protection anti-robots côté BnF, même avec UA navigateur) | Utiliser l'API IIIF/SRU depuis Kaggle ou un autre environnement autorisé ; sinon téléchargement manuel | ouvert |
| 2026-12-06 | regesta-imperii.de | HTTP 403 depuis l'environnement Claude | Idem (tester depuis Kaggle) | ouvert |
| 2026-12-06 | Environnement Claude Code | Pas de GPU (4 vCPU, 15 Go RAM, ~59 Go disque) | Calcul lourd sur Kaggle (T4×2, TPU v5e-8) | contourné |
| 2026-12-06 | Kaggle (quota) | Aucune API officielle ne donne le quota restant | Vérifier dans l'interface Kaggle ; matériel vérifié dans chaque noyau | ouvert |
