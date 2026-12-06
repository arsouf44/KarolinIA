# OBJECTIF ET CHEMIN — KAROLIN UNIVERSALIS

Mis au clair le 2026-12-06 après relecture intégrale du cahier (`docs/CAHIER_DES_CHARGES.md`) et
la consigne du commanditaire : *le modèle doit TOUT connaître par cœur — chaque acte, chaque
sceau, chaque légende, chaque matrice, chaque formule, chaque pratique, chaque différence —,
savoir expliquer chaque chose, comprendre pourquoi, chercher et trouver, répondre jusqu'aux
questions non résolues, avec un esprit critique parfait et JAMAIS d'hallucination.*

## 1. L'objectif en une phrase

Construire l'instrument qui permettra ensuite, avec Claude, une étude de 5 000 à 6 000 pages dont
le but n'est pas de commenter l'histoire des chancelleries mais de **comprendre le sens de chaque
chose et de trouver des réponses**. Pour cela, le modèle doit :
(a) **savoir** tout ce que les sources accessibles permettent de savoir, à l'identique ;
(b) **voir** (sceaux, matrices, monogrammes, écritures) mieux qu'un œil humain sur tout le corpus à la fois ;
(c) **lire** les actes (écriture, latin, formulaire) ;
(d) **expliquer et découvrir** (pourquoi, mécanismes, hypothèses concurrentes, réfutation) ;
(e) **ne jamais affirmer ce qui n'est pas prouvé**.
L'étude elle-même n'est pas rédigée dans cette mission (cahier, limite absolue du mandat).

## 2. Ce que chaque exigence veut dire techniquement

| Exigence | Ce qui la réalise | Pourquoi ainsi |
|---|---|---|
| **Tout connaître par cœur** | Une **mémoire exacte** : chaque unité de connaissance est un enregistrement vérifié, relié à sa source (cote, édition, page, région d'image), interrogeable exhaustivement dans toutes les directions | Les poids d'un réseau retiennent approximativement et inventent quand ils oublient (cahier §2.1). « Par cœur » = restitution **à l'identique**, ce que seule une mémoire exacte garantit. Les poids apprennent à *comprendre* et à *retrouver* ; la mémoire *conserve* |
| **Voir mieux que l'expert** | Composants visuels **entraînés** sur le corpus : identification de sceaux/matrices en monde ouvert, comparaison locale géométrique (« même matrice ? » avec preuve localisée), monogrammes, mains | Un expert ne compare pas 4 000 photographies à la fois ; le modèle si, avec des coordonnées dans l'image originale |
| **Lire les actes** | HTR médiéval (CATMuS/CREMMA) affiné, segmentation diplomatique, latin et ancien français | Sans texte des actes, ni formules ni recognitions ne peuvent être connues |
| **Expliquer, comprendre pourquoi, trouver** | **Moteur d'enquête** : question → population exhaustive → faits → contre-exemples → historiographie (avec pages) → hypothèses concurrentes (y compris ordinaires) → prédictions testables → tests → conclusion graduée ; LLM adapté au domaine pour formuler, vérificateur pour contrôler | Décrire ≠ expliquer (cahier §16-17). Une explication n'est retenue que si ses prédictions ont été confrontées aux sources |
| **Jamais d'hallucination** | **Barrière de vérification déterministe** : toute affirmation factuelle doit pointer vers un enregistrement ou une page de source ; citation contrôlée mot pour mot ; sinon elle est étiquetée *hypothèse* ou *inconnu*, jamais présentée comme fait | Une consigne « n'hallucine pas » ne suffit pas (cahier §19). La garantie porte sur ce qui franchit la barrière ; elle est mesurée par des tests adversariaux (fausses références, prémisses fausses, questions sans réponse) |
| **Meilleur que les plus grands experts** | Banc d'essai par tâche (identification, rappel exhaustif, lecture, traduction, vérification, explication) avec cas inédits | Le cahier (§1.1, §22) exige de le **démontrer tâche par tâche**, pas de le postuler |
| **Entraîné sur toute la littérature** | Acquisition **de tout ce qui est légalement accessible** ; tout entre en mémoire (consultation) ; l'entraînement des poids se fait sur ce dont la licence le permet | Les droits et les refus d'accès des éditeurs s'imposent (cahier §10) ; ce qui ne peut entrer dans les poids reste interrogeable mot pour mot dans la mémoire |

**Les unités à connaître par cœur** (chacune = un type d'enregistrement, avec sources et statut) :
acte juridique ; témoin (original, copie, vidimus, faux…) ; photographie et région ; souverain,
reine, régent ; personnel de chancellerie (chancelier, notaire, référendaire) ; formule (par partie
du discours diplomatique) ; recognition ; monogramme et ses variantes ; **sceau-type, matrice,
empreinte, légende** ; contre-sceau ; mode d'apposition et d'attache ; type diplomatique ;
institution ; lieu ; publication, page et citation ; interprétation et désaccord ; hypothèse ;
question ouverte.

## 3. Où nous en sommes (mesuré le 2026-12-06)

| Domaine | État réel | Écart à combler |
|---|---|---|
| Actes / témoins | 2 443 notices Karolin en mémoire exacte, 1 700 avec images (4 153 photographies) | Intégrer les autres répertoires (CARo, ChLA, Regesta, Diplomata Belgica…) |
| **Texte des actes (formules, recognitions)** | **Quasi absent** : les notices Karolin n'ont pas de transcription ; 145 légendes ou souscriptions courtes | **Priorité n° 1** : éditions anciennes présentes sur Internet Archive (vérifié le 2026-12-06 : Tardif 1866, Sickel 1867, MGH *Diplomata imperii* I, recueils de Prou 1908, Halphen-Lot 1908, Lauer 1914, Delaborde 1916) — droits établis édition par édition (date de décès des auteurs) —, puis HTR |
| **Sceaux, matrices, légendes** | 96 types Douët d'Arcq (92 légendes) ; statut de sceau sur 1 678 témoins ; aucune étiquette de matrice | Légendes de toutes les empreintes ; Douët d'Arcq 1863 et inventaires Demay (présents sur Internet Archive) ; constitution des matrices (comparaison visuelle + apprentissage actif) |
| Monogrammes | 61 mentions | Repérage visuel sur toutes les images, typologie |
| Littérature | 3 677 publications localisées ; **163 lues en texte intégral** (25 297 pages, HAL et Internet Archive) | Persée (2 457, sous licence ouverte) bloqué par son robots.txt ; MGH refuse les robots d'IA ; Gallica refuse l'accès d'ici → **action du commanditaire** (§5) |
| Vision entraînée | E1 (plongements de 5 fondations) en cours ; adaptateur codé, pas encore entraîné | E2a (CPU), puis E2b (GPU/TPU, seulement quand tout est prêt) |
| Lecture / latin / raisonnement | Non commencé (hors vérificateur) | Phases C et D |
| Anti-hallucination | Vérificateur V1–V6 testé (citations contrôlées page par page) | Banc adversarial complet ; barrière branchée sur toutes les sorties |

Aucune performance de modèle n'est encore revendiquée.

## 4. Le chemin (ordre d'exécution, chaque étape a un critère d'acceptation)

**Phase A — Mémoire « par cœur » (maintenant, CPU).**
A1 schéma complet des unités du §2 (formule, recognition, matrice, empreinte, légende, personnel…).
A2 éditions du domaine public → texte latin des actes, aligné sur les témoins Karolin (cote, date, bénéficiaire).
A3 légendes et descriptions sigillaires (Douët d'Arcq complet, Demay…) liées aux empreintes photographiées.
A4 littérature : tout le légalement accessible, en texte intégral paginé, avec registre de couverture.
*Critère* : **examen « par cœur »** tiré au hasard (acte obscur, région d'image, légende, formule,
publication, recherche inverse à partir d'une lettre de légende ou d'un trait) — réponse exacte et
sourcée, ou « non disponible dans les sources acquises » ; jamais de réponse inventée.

**Phase B — Perception (E1 → E2a sur CPU → E2b sur GPU/TPU quand données + code prêts).**
Identification sceau → souverain → type → **matrice**, monde ouvert calibré, comparaison locale
avec preuve visuelle, monogrammes, détail → acte. *Critère* : gain mesuré sur l'évaluation sans
fuite par rapport aux fondations non adaptées (IC 95 %).

**Phase C — Lecture.** HTR évalué puis affiné sur lignes alignées (éditions ↔ images) ;
segmentation du formulaire ; traduction. *Critère* : CER mesuré ; segmentation évaluée sur éditions.

**Phase D — Explication et découverte.** LLM ouvert adapté (TPU) sur textes entraînables et
dossiers vérifiés ; moteur d'enquête ; dossiers pilotes P1–P5 instruits jusqu'à épuisement des
preuves disponibles. *Critère* : chaque dossier passe le vérificateur ; hypothèses concurrentes et
contre-exemples présents ; prédictions testées.

**Phase E — Esprit critique mesuré.** Fausses références, prémisses fausses, citations détournées,
questions sans réponse, attributions tentantes mais fausses. *Critère* : 0 fait inventé franchissant
la barrière sur le banc ; taux d'abstention justifiée publié.

**Phase F — Livraison.** Poids et adaptateurs, mémoire, index, MCP/CLI, test de rechargement
depuis un environnement propre, carte du modèle, registre des lacunes.

## 5. Ce qui dépend du commanditaire (actions minimales)

1. **Persée** : demander un corpus pour la fouille de textes (recherche non commerciale), ou
   déposer les PDF voulus dans `data/literature/persee/` (2 457 documents, tous sous CC BY-NC-SA).
2. **MGH (dMGH)** : autorisation écrite, ou dépôt manuel des volumes Diplomata nécessaires.
3. **Gallica** : accès bloqué depuis cet environnement (HTTP 403) ; dépôt manuel ou autre voie autorisée.
4. **Q3** : statut des photographies Kornbluth pour l'entraînement. **Q4** : contenu de la boîte mbox dans R2.
5. Quota réel : GPU **6 h/semaine**, TPU 20 h/semaine — le GPU ne sera lancé que lorsque modèle et données seront prêts (D-010).

## 6. Ce qui ne sera jamais fait

Compléter un passage illisible, inventer une référence, une observation ou une découverte,
présenter une hypothèse comme un fait, forcer une attribution pour éviter « indéterminé »,
revendiquer une supériorité non mesurée. Quand les sources ne permettent pas de savoir, le modèle
dit **ce qui manque** et **comment le chercher**.
