# Registre des droits

Autorisations distinguées : **consultation** (C), **stockage** (S), **entraînement** (E),
**redistribution** (R). `?` = à établir ; `non` = interdit ; `oui` = établi (avec justification).

## Images (corpus Karolin, bucket R2 `karolin-images`, publié par le commanditaire)
| Source / crédit | C | S | E | R | Justification / action |
|---|---|---|---|---|---|
| Archives nationales (SIV, cartons des rois K, AE/II) | oui | oui | ? → oui (recherche) | ? | Images diffusées par les AN ; réutilisation des données publiques (loi pour une République numérique, licence ouverte Etalab pour les données publiques des AN — à vérifier image par image pour les clichés anciens). Entraînement autorisé au titre de la fouille de textes et de données (art. L122-5-3 CPI / directive 2019/790 art. 3-4) pour la recherche. |
| Gallica (BnF) | oui | oui | oui (recherche, non commercial) | non (sans accord BnF) | Conditions Gallica : réutilisation non commerciale libre avec mention. |
| Illuminierte Urkunden (Graz, G. Bartz), Monasterium | oui | oui | ? | non | Licences variables (souvent CC BY-NC) — à vérifier par notice. |
| e-chartae (St. Gallen), Marburg (Arcinsys), autres archives | oui | oui | ? | ? | Conditions propres à chaque dépôt — à vérifier. |
| **Photographies G. Kornbluth** (kornbluthphoto.com) | oui | oui (Karolin) | **exclu par défaut** | **non** | Droit d'auteur d'un photographe professionnel. Exclues de l'entraînement tant qu'un accord ou une exception n'est pas établi ; conservées pour consultation/évaluation. `rights_class = restricted_photographer_copyright` dans le manifeste. |
| `transfer/…/karolin_lot4.mbox` (R2) | **non traité** | — | — | — | Boîte aux lettres électronique : peut contenir des données personnelles. Non ouverte. Décision du commanditaire requise. |
| `telechargements/karolin-site-complet.zip` (52 Go) | non traité | — | — | — | Archive du site, redondante avec les objets `images/` ; non téléchargée. |

## Littérature
Le registre détaillé par publication est `research/bibliography/coverage.jsonl` (champ `rights`).
Registres détaillés : `research/bibliography/coverage_{hal,persee,ia}.jsonl` (statut + C/S/E/R par document).
Constats du 2026-12-06 :
- HAL : 1 118 publications ; 149 avec fichier déposé ; licences déclarées par document (100
  « autorisation HAL » par défaut, 41 Creative Commons/Etalab, 7 « copyright »). E = oui seulement
  pour les licences ouvertes ; autres : « exception TDM recherche à confirmer », hors entraînement.
- Persée : 2 457 documents, tous déclarés CC BY-NC-SA 3.0 FR sur data.persee.fr ; texte intégral
  non acquis (robots.txt de www.persee.fr) — voir BLOCKED_ACCESS.
- Internet Archive : acquis seulement si NOT_IN_COPYRIGHT, antérieur à 1900 ou sous licence ouverte.
Règles : Persée (conditions d'utilisation Persée : usage non commercial, citation) ; HAL (licence
déclarée par document, souvent CC BY) ; Internet Archive (domaine public pour les ouvrages anciens) ;
MGH (dMGH : consultation libre ; conditions de réutilisation à vérifier avant entraînement).
Aucun texte n'entre dans un corpus d'entraînement sans statut E = oui.
