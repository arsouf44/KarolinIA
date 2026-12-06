# Gestion des secrets

Le dépôt est **public**. Aucun secret ne doit y figurer.

Variables attendues (fichier `~/.config/karolin/secrets.env`, mode 600, hors dépôt) :
- `KAGGLE_API_TOKEN` — jeton API Kaggle (CLI ≥ 1.7 / 2.x)
- `HF_TOKEN` — jeton Hugging Face (écriture, pour publier les artefacts)
- `CF_ACCOUNT_ID`, `CF_API_TOKEN` — Cloudflare, **usage en lecture seule exclusivement**

Recommandé : enregistrer ces jetons comme secrets réseau de l'environnement Claude Code
(injectés par le proxy, persistants entre sessions) plutôt que dans un fichier ; et les révoquer
puis les régénérer s'ils ont été exposés (par exemple collés dans une conversation).
Dans les noyaux Kaggle, aucun jeton n'est requis : les images sont lues sur l'URL publique R2
et les sorties sont récupérées par `kaggle kernels output` depuis l'environnement de pilotage.
