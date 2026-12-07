# knowledge/ontology — ontologie de la mémoire exacte (cahier §26)

`ontology.json` est **généré** depuis le schéma réel de `knowledge/karolin.db` (lecture seule) par
`python knowledge/ontology/build_ontology.py` :

- **types d'entités** : les tables de la mémoire (hors index plein texte), avec colonnes, clé et nombre de lignes ;
- **relations** : les clés étrangères déclarées, plus les rattachements par colonne que le code utilise sans clé
  déclarée (`sovereign_id`, `queen_id`, `publication_id` des tables `lit_*`), marqués comme tels ;
- **types épistémiques** : les dix catégories du vérificateur (`src/karolin/epistemic/verifier.py`) et ce que
  V6–V8 exigent de chacune.

Ce n'est **pas** encore une ontologie diplomatique : il manque les parties du discours, les offices et personnes de
chancellerie, les matrices, empreintes et contre-sceaux, les lieux normalisés, les intervalles de dates
(voir `registers/REQUIREMENTS_MATRIX.md` §7.6 et l'architecture cible de l'audit du 2026-12-07).
