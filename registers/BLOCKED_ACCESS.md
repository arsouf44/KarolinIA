# Registre des accès bloqués ou restreints

| Date | Ressource | Constat | Action minimale requise | Statut |
|---|---|---|---|---|
| 2026-12-06 | gallica.bnf.fr | HTTP 403 depuis l'environnement Claude (protection anti-robots côté BnF, même avec UA navigateur) | Utiliser l'API IIIF/SRU depuis Kaggle ou un autre environnement autorisé ; sinon téléchargement manuel | ouvert |
| 2026-12-06 | regesta-imperii.de | HTTP 403 depuis l'environnement Claude | Idem (tester depuis Kaggle) | ouvert |
| 2026-12-06 | Environnement Claude Code | Pas de GPU (4 vCPU, 15 Go RAM, ~59 Go disque) | Calcul lourd sur Kaggle (T4×2, TPU v5e-8) | contourné |
| 2026-12-06 | Kaggle (quota) | Aucune API officielle ne donne le quota restant | Vérifier dans l'interface Kaggle ; matériel vérifié dans chaque noyau | ouvert |
| 2026-12-06 | www.persee.fr (texte intégral, 2 457 publications de la bibliographie) | robots.txt : `User-agent: * / Disallow: /` — exploration automatisée refusée aux robots génériques. Les documents sont sous CC BY-NC-SA 3.0 FR (vérifié sur data.persee.fr pour les 2 457), donc les droits ne sont pas l'obstacle. Métadonnées et licences acquises via data.persee.fr (SPARQL, autorisé) | Demander à Persée un corpus pour la fouille de textes (finalité de recherche non commerciale), ou dépôt manuel des PDF par le commanditaire dans `data/literature/persee/` | ouvert |
| 2026-12-06 | www.cn-telma.fr (base ARTEM, chartes originales antérieures à 1121) | HTTP 502 au tunnel du proxy (hôte injoignable, pas un refus de politique) | Réessayer ; vérifier la licence de réutilisation des transcriptions avant usage | ouvert |
| 2026-12-06 | www.dmgh.de (éditions MGH : Diplomata, dont DD Merov. et DD Karol.) | robots.txt refuse explicitement les robots d'IA (`ClaudeBot`, `anthropic-ai`, `Claude-Web`, `GPTBot`…). Le projet respecte ce refus : aucune collecte automatisée | Autorisation écrite des MGH, ou dépôt manuel par le commanditaire des volumes nécessaires (usage scientifique) dans `data/literature/mgh/` | ouvert |
