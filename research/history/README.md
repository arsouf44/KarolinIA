# research/history — méthodologie historique effectivement appliquée (cahier §26)

Ce dossier décrit la méthode historique **telle qu'elle est codée et mesurée**, pas une méthode idéale. Chaque
règle renvoie au code qui l'applique et, quand il existe, au résultat qui la mesure.

## 1. Statuts épistémiques
Toute proposition porte un type parmi dix (observation directe, information éditoriale, information archivistique,
résultat expérimental, fait documenté, interprétation historiographique, inférence, hypothèse, reconstruction,
inconnu), défini dans `src/karolin/epistemic/verifier.py` et décrit dans `knowledge/ontology/ontology.json`.
Le vérificateur (V1–V8) refuse de présenter comme validé :
- une hypothèse, une reconstruction ou un inconnu, par nature ;
- une proposition dont la citation n'existe pas mot pour mot dans la source (V2) ;
- depuis le 2026-12-07 : un fait documenté sans deux sources indépendantes (V6) ni source primaire ou édition
  (V8), un énoncé que la citation ne porte pas (V7 : noms, numéros de règne, dates, nombres, mots de contenu,
  négation), un énoncé contenant un marqueur modal (V8 : il devient hypothèse).
Limite : V7 est un contrôle par règles ; l'implication par le sens (paraphrase) n'est pas contrôlée.

## 2. Une citation exacte n'est pas encore une preuve : le contexte (D-019)
`src/karolin/epistemic/context.py` classe le passage autour d'une formule : formule dans un acte, commentaire
éditorial, citation secondaire, paraphrase, formule générique de manuel, apparat critique, incertain. Origine :
dans le dossier P4 v1, une notice de l'éditeur (Bouquet, *RHF* t. 9, p. 674) avait été comptée comme formule de
recognition. Mesure sur l'échantillon C tenu à l'écart : 26/29 (`evaluation/results/context_classifier_p4.json`).
Étiquettes posées par l'agent ; seule la classe « recognition » est couverte.

## 3. Le dossier explicatif (cahier §17.1 ; D-018)
`src/karolin/engine/dossier.py` : une spécification écrite avant calcul (`research/dossiers/specs/*.json`) fixe la
question, les facettes, les tests et leurs critères. Le moteur relève toutes les occurrences, les regroupe par acte,
écarte les contextes non admissibles, cherche l'historiographie (antériorité), applique les tests, confronte des
hypothèses concurrentes et vérifie chaque proposition. Dossiers produits : `research/dossiers/P4_recognitions/`
(v1, v2) et `research/dossiers/P1_iconographie_feminine/v1.json`.
Limite principale : les hypothèses sont encore **écrites à la main** dans les spécifications ; l'enquête autonome
(anomalie → hypothèses concurrentes → tests → nouveauté → révision) reste à construire.

## 4. Antériorité et nouveauté (D-025)
Aucune « découverte » sans recherche d'antériorité : `karolin.knowledge.novelty` (verdicts relatifs au corpus
lu, jamais « inédit » dans l'absolu) et `karolin.knowledge.anteriority`. Mesure à ce jour : la fouille v2 a produit
237 candidats ; les 8 non trouvés dans le corpus lu sont, après lecture, connus de la diplomatique ottonienne
(registre `registers/REQUIREMENTS_MATRIX.md`). La détection de nouveauté elle-même n'est pas mesurée.

## 5. Biais déclarés
Conservation des originaux, choix des éditeurs, qualité de l'OCR, couverture inégale de la littérature
(corpus allemand sur les chancelleries ottoniennes peu présent ; Dalas 1991 et Nielen 2011 non acquis) : ils
sont rappelés dans les limites de chaque dossier, sans correction statistique à ce jour.
