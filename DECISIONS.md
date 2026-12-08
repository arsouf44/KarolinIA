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

**D-012 — 2026-12-06 — Déclaration de droits du commanditaire.** Le commanditaire déclare détenir
les autorisations signées des auteurs pour l'usage de leurs publications (consultation, stockage,
entraînement). Conséquence : statut E = « oui (autorisations des auteurs déclarées le 2026-12-06) »
pour les textes acquis par des voies autorisées (Internet Archive, OpenAlex/accès ouvert, dépôts du
commanditaire). La redistribution (R) reste « non » : aucun texte n'est versionné dans le dépôt
public (`data/literature/` et `data/training/` exclus) ; seuls les registres le sont. La
déclaration ne lève pas les refus des plateformes (robots.txt) : elle porte sur les droits, pas sur
l'accès (D-013).

**D-013 — 2026-12-06 — Règle robots.txt stricte et incident HAL.** Tout refus de robots.txt est
respecté pour notre agent et pour les agents d'IA d'Anthropic (ClaudeBot, anthropic-ai,
Claude-Web) ; les signaux `Content-Signal: ai-train=no / ai-input=no` valent refus ; le refus d'un
hôte principal s'étend aux autres hôtes du même opérateur (HAL, Persée, Academia, MGH) ; chaque
redirection est contrôlée (`src/karolin/sources/robots.py`). **Incident** : la collecte HAL
antérieure n'avait pas vérifié le robots.txt de hal.science, qui nomme `anthropic-ai` ; dès le
constat, tout accès HAL a été arrêté et les 136 textes acquis ont été mis à l'écart
(`data/literature/_quarantaine/hal`, exclus de la mémoire et de tout entraînement). La voie CORE
(API agrégeant les archives ouvertes) a été écrite (`src/karolin/sources/core.py`) mais **pas
exécutée** : l'action a été refusée par le contrôle de sécurité de la session ; la décision revient
au commanditaire. Voies effectives : Internet Archive (volumes anciens de Persée, éditions
anciennes), OpenAlex/accès ouvert autorisé, et **dépôt manuel** des PDF par le commanditaire
(`python -m karolin.sources.deposit`).

**D-014 — 2026-12-06 — Corpus d'entraînement texte v0.** Assemblé depuis la mémoire exacte
(`python -m karolin.training.text_corpus`) : aucun texte sans E = oui ; pages dédoublonnées ;
pages illisibles écartées ; partition par publication (2 % test, 2 % validation) sans fuite
(vérifiée) ; fiches (témoins, sceaux, souverains) toutes en entraînement, champs vides jamais
complétés ; ordre de consommation par paliers (fiches → bibliographie/dépôts → découvertes →
volumes entiers) parce que le quota ne permet pas de consommer tout le corpus (cahier §21.1).
Sondes de mémoire exacte avec abstention (`karolin.training.probes`) pour mesurer avant/après.

**D-015 — 2026-12-06 — Base du LLM adapté (L1) : Qwen3-8B, QLoRA sur T4.** Motifs : licence
Apache 2.0 ; disponible comme entrée Kaggle Models (`qwen-lm/qwen-3/transformers/8b`, internet
coupé possible) ; multilingue (français, allemand, latin présents dans les données de
pré-entraînement) ; 8 B en 4 bits tient sur une T4 de 16 Go avec LoRA. Le choix est révisable par
mesure : le noyau évalue d'abord le modèle de base inchangé (perplexité, sondes), le gain est
déclaré même nul. Le test fumée du code se fait sur CPU avec Qwen3-0.6B (même famille, même
tokeniseur).

## D-016 — L1 v0 : protocole de mesure et garde-fous GPU (2026-12-06)
- Fiches répétées 2 fois et entrelacées à 50 % (en mots) avec la littérature ordonnée par priorité : à
  budget de quelques millions de jetons, la mesure des sondes en livre fermé n'a de sens que si les
  fiches sont vues plus d'une fois. La part de corpus réellement consommée est consignée (`last_segment`).
- Évaluation par lots ; sondes tenues à l'écart (questions jamais vues en SFT, fiches vues en CPT) et
  sondes rejouées (vues) rapportées séparément ; taux d'invention = réponse donnée là où la notice est muette.
- fp16 sur T4 : GradScaler ; embeddings d'entrée remis en fp16 après préparation 4 bits ; repli
  automatique à séquences de 512 si la mémoire déborde ; adaptateur CPT enregistré avant la SFT.
- Budget 2,5 h (quota hebdomadaire 6 h) : réserve pour E2b la même semaine.

## D-017 — Citations : résolution sans invention (2026-12-06)
Une référence est rattachée seulement si le titre candidat est couvert à ≥ 0,8 par la référence ET que
l'auteur ou l'année (±1) concorde. Ordre : mémoire exacte (sans réseau) → OpenAlex par titre
(`title.search`) → OpenAlex plein texte → Internet Archive (avant 1931). Le reste est consigné
« non identifié », jamais complété. Sous-numéros de cote : « n° 12/1 » ne désigne que 12/1 ;
sans sous-numéro, rattachement marqué ambigu.

## D-018 — Moteur explicatif R1 : déterministe, spécifié avant calcul (2026-12-06)
Le dossier d'enquête (cahier §17.1) est produit par un moteur sans modèle génératif : une
spécification JSON fixe l'ancre, les facettes, les champs, les tests et leurs critères (Fisher exact,
permutation, renvois croisés ; seuils d'effectif sous lesquels le verdict est « indécidable ») et les
hypothèses concurrentes, dont les explications ordinaires exigées (individu, atelier, biais de
transmission, hasard). Chaque fait est une citation exacte vérifiée à la page (V1–V6) ; les actes, pas
les réimpressions, sont comptés (union-find) ; les formules citées dans un discours savant moderne et
les fragments non conformes à la grammaire de la clause sont exclus des statistiques et listés à part.
Les hypothèses formulées par l'agent sont étiquetées comme telles et confrontées à l'historiographie
retrouvée. Le LLM (L1) ou Claude interprète ensuite le dossier sous contrôle du vérificateur ; il peut
écrire une spécification nouvelle (outil MCP `build_dossier`), le calcul restant déterministe.

## D-019 — Contexte et pertinence des citations avant tout comptage (2026-12-06)
Une citation exacte peut être fausse dans son usage. Cas réel (P4 v1) : « Arnulfus Cancellarius seu
Notarius jussu Imperatoris quedam Diplomata recognovit » (Bouquet, *RHF* t. 9, p. 674) a été compté comme
une formule. C'est en fait la notice de l'éditeur sur le personnel de Louis de Provence, placée avant le
diplôme n° I.

Désormais, toute occurrence est classée par `karolin.epistemic.context` à l'aide d'indices
déterministes publiés avec le verdict. Les classes sont :
- formule dans un acte ;
- citation secondaire ;
- commentaire éditorial ;
- apparat critique ;
- formule schématique de manuel ;
- paraphrase ;
- incertain.

Seules les deux premières entrent dans les statistiques. Les autres sont listées à part, avec leurs
indices.

Les règles ont été mesurées sur des échantillons tenus à l'écart. L'accord d'admission est passé de
35/48 (v1) à 31/41 (v2) puis à 26/29 (v3) ; voir `evaluation/results/context_classifier_p4.json`. Ces
étiquettes ont été posées par l'agent, pas par un spécialiste.

Pour les questions descriptives (mode fenêtre), un contrôle de pertinence exige que le passage porte
sur l'objet de la question : nom de souverain de la période, exclusion héraldique et privée, exclusion
des listes bibliographiques. Les fiches sont filtrées par souverain. Le même contrôle s'applique à
l'historiographie.

Cas réel (P1 v1 initial) : 139 actes « focaux » étaient des sceaux privés Clairambault. Après contrôle,
il reste un seul objet, le sceau-gemme de Carloman, décrit par trois sources. L'antériorité (Geib 1891)
a été retrouvée.

## D-020 — Actes extraits un par un des éditions ; liens aux témoins à deux niveaux (2026-12-06)
Les éditions de sources étaient en mémoire comme pages. Le cahier exige des actes. `karolin.acts.extract`
découpe chaque édition en actes sans liste propre à une édition :
- un **début** est une invocation (OCR toléré) ou une intitulation royale ;
- une **fin** est une clause de date à majuscule (« data » minuscule est un participe) close par
  « Amen » ou « feliciter » en mot entier (pas « testamen »), ou la proposition de date suivie des
  souscriptions (signa capétiens, date de chancellerie) ;
- un acte sans protocole fort ni eschatocole est écarté et compté.

L'en-tête de l'éditeur est conservé (date, tradition, cotes). Les numéros sont contrôlés par
séquence, sans rien inventer. Les textes sont hors dépôt (`data/acts/`). L'index sans texte est
versionné.

Les liens aux témoins ont deux niveaux :
- **fort** : cote AN imprimée dans l'en-tête ;
- **probable** : même année, souverain compatible, et recoupement de noms propres ou de la date
  jour-mois. Les prénoms, « Paris » et les noms de souverains ne comptent pas. Le meilleur candidat
  doit être unique.

Tous les liens probables proposés ont été lus. Les 5 faux ou douteux ont fixé les règles actuelles,
qui les écartent. Il n'y a pas d'échantillon tenu à l'écart pour les liens : leur précision n'est pas
mesurée indépendamment. La segmentation est mesurée : 34/40 aux deux bornes sur l'échantillon C, tenu
à l'écart de la version évaluée.

## D-021 — Pertinence par page ; corpus v1 pondéré ; priorité par palier (2026-12-07)
Les volumes entiers d'Internet Archive (priorité 3 du corpus v0) mêlaient des éditions de diplômes
(Bouquet, MGH, Giry, *Nouveau traité*) et des articles hors du domaine (philologie romane, histoire
moderne, antiquité). En v0, une page de *Romania* pesait autant qu'une page de Sickel, et Bouquet
passait après tout article OpenAlex.

`karolin.training.relevance` donne à chaque page un score lexical déterministe, publié avec ses
indices. Ce score n'est pas un classifieur appris : il est relisible et ne demande aucun calcul.
- **Score** : termes du domaine, formules d'actes, souverains, par 1 000 mots ; pénalités pour les
  marqueurs modernes et ceux de la fin du Moyen Âge.
- **Lissage** sur ±2 pages.
- **Plancher par publication, mesuré** : une publication pertinente pour au moins la moitié de ses
  pages garde toutes ses pages au palier `pertinent`. C'est le cas des calendriers et des tables d'un
  manuel de diplomatique.
- **Poids** : cœur et pertinent 1 ; périphérique 0,25 ; hors sujet 0.

Protocole :
- seuils fixés sur 48 pages (calibration) ;
- lissage et plancher conçus après lecture des erreurs sur 40 autres pages (dev, qui n'est plus une
  mesure indépendante) ;
- mesure finale sur 40 pages tirées ensuite, jamais vues (test).

Résultats sur le test :
- aucune page pertinente n'est perdue (6/6) ;
- 16 des 23 pages hors sujet sont à poids nul ;
- 7 des 11 pages périphériques gardent un poids plein (précision 0,43).

Le filtre retire donc le hors-sujet mais baisse peu le périphérique. Les effectifs sont petits.
L'étiquetage est celui de l'agent, non validé par un spécialiste.

Corpus v1 (`text_corpus --relevance`) :
- un segment ne mêle jamais deux paliers et porte `relevance` et `weight` ;
- priorité : 0 fiches, 1 cœur, 2 pertinent, 3 périphérique, 4 hors sujet ;
- le corpus v0 reste figé, car c'est la référence de L1.

Le noyau L1 actuel n'utilise pas encore `weight`. Le prochain noyau échantillonnera selon ce poids.

## D-022 — Réponse vérifiée : aucune affirmation tirée des poids (2026-12-07)
Le commanditaire demande un modèle qui n'hallucine jamais. Aucun modèle de langue ne garantit cela
par ses poids : L1 invente encore dans 9,3 % des cas sur les questions sans réponse. La garantie
vient donc de l'architecture (P1, P4). `karolin.inference.grounded` répond à une question sur un
témoin en quatre étapes :
1. **Entité** : un identifiant inconnu est refusé.
2. **Champ** : le champ demandé est fixé par le foyer interrogatif, puis par des indices lexicaux.
3. **Prémisse** : une prémisse contredite par la notice est signalée.
4. **Réponse** : la valeur est tirée de la notice, puis vérifiée mot pour mot (V1–V6) dans la notice
   brute. Sinon, le système s'abstient.

Pour un texte rédigé par un modèle, `gate_text` retire toute phrase qui ne reprend pas une
proposition validée.

Banc (`karolin.evaluation.grounded_eval`) sur les témoins tenus à l'écart de L1 :
- 9 911 questions : gabarits, paraphrases de développement et de test, entités inventées, prémisses
  fausses, hors domaine ;
- résultat : **0 affirmation fausse**.

La première mesure avait trouvé 26 erreurs. Toutes venaient d'un même défaut : un identifiant long
tronqué, que le système déclarait inexistant. Elle avait aussi trouvé 209 réponses vraies mais hors
question.

Ces erreurs ont été corrigées sur le jeu de développement. Le jeu de test (B2) avait été écrit avant
les corrections : 4 220/4 220 questions correctes.

Limites :
- le banc ne couvre que les champs des notices ;
- les questions ouvertes relèvent du moteur de dossiers, dont le taux d'erreur à grande échelle n'est
  pas mesuré ;
- questions et paraphrases sont écrites par l'agent.

## D-023 — Vision : l'adaptateur E2a reste ; texte : entraînement L2 sur TPU (2026-12-07)

**Vision (§22, ablation).** E2b, une LoRA sur 8 blocs de DINOv3-H+, a été mesurée sur le pli 0 tenu
à l'écart, avec 4 époques dans le budget de 1,2 h.

Contre le modèle gelé, elle gagne :
- souverain d'un sceau : +11,5 points ;
- souverain d'un document : +9,6 points ;
- datation : erreur réduite de 10,3 ans.

Contre l'adaptateur E2a sur les représentations gelées, elle perd :
- souverain d'un document : −14,6 points [−20,5 ; −7,5] ;
- détail → recto, R@1 : −19,5 points.

Le cahier interdit de garder une architecture coûteuse pour son seul nombre de paramètres. Le
composant visuel reste donc l'adaptateur E2a. Une reprise de la LoRA n'aurait de sens qu'avec
l'adaptateur E2a entraîné sur les représentations LoRA, et plus d'époques.

**Texte.** Le débit de L1 sur un T4 (161 jetons/s) rend le CPT intégral infaisable sur GPU. La voie
retenue est le TPU v5e-8 (20 h par semaine), avec ce montage :
- Qwen3-8B dans KerasHub/JAX, réparti en 2 × 4 (lot × modèle) ;
- LoRA sur les 7 projections ;
- chaque facteur LoRA réparti comme son poids. Sinon la correction A·B est calculée en entier sur
  chaque cœur, ce qui a saturé la mémoire au test sur 8 appareils simulés.

`kaggle/l2_tpu` mesure le débit.

`kaggle/l2_train` entraîne, en quatre étapes :
1. CPT sur le corpus v1 pondéré (D-021) ;
2. supervision « lecture fidèle » : `karolin.training.grounded_sft`, preuve → réponse ou abstention,
   preuve d'un autre témoin refusée, prémisse fausse corrigée ;
3. mesure avant/après sur les témoins tenus à l'écart et les formulations B2 ;
4. LoRA enregistrée avec son SHA-256.

Le commanditaire a demandé (2026-12-07) de lancer L2 dès la mesure du débit TPU. Le budget est fixé
d'après ce débit. Le modèle de langue reste un lecteur derrière la barrière de D-022 : son taux
d'invention est mesuré, mais ce n'est pas lui qui garantit l'absence d'affirmation fausse.

## D-024 — Dépôts du commanditaire : toujours en entraînement (2026-12-07)

Le commanditaire a déposé le 2026-12-07 deux documents, « à ajouter dans le jeu de données » :
- la version anglaise révisée de *Crystal clear* (M.-A. Nielen), 22 feuillets numérisés sans couche
  texte, lus par OCR Tesseract eng+fra+lat (lisibilité 0,994). Elle est rattachée à la version
  française déjà en base (`pub:depot:2367f773247c7c1f`) ;
- un extrait Word sans auteur ni référence, sur l'intaille du sceau d'Henri de France (1141) et
  celles de Louis VII. Il est cité seulement comme « extrait déposé par le commanditaire ».

La partition du corpus par empreinte (2 % test, 2 % validation) avait placé l'extrait en test, donc
hors entraînement. Règle adoptée : une publication déposée par le commanditaire va en entraînement,
avec tout son groupe de quasi-doublons, pour qu'aucune fuite ne reste vers la validation ou le test
(`karolin.training.text_corpus.sponsor_deposits`).

Effet sur le corpus v1 reconstruit :
- une seule publication a changé de partition (test : 31 → 30 publications) ;
- aucune fuite entre partitions ;
- aucune mesure antérieure n'est touchée, car aucune ne reposait sur le test du corpus v1.

La nouvelle version du jeu Kaggle `karolin-text-v1` (train sha256 `e1450dd8…`) est prête avant le
lancement de L2.

Lecteur : `karolin.sources.deposit` accepte désormais les .docx et date chaque dépôt au jour réel. Le
champ `ocr_langs` des overrides fixe, document par document, les langues de l'OCR.

## D-025 — Priorité à la connaissance de la littérature et à l'inédit (2026-12-07)

Consigne du commanditaire, 2026-12-07 : l'analyse visuelle n'est pas la mission principale. Le modèle
servira, avec Claude, à une étude massive qui doit :
- tout expliquer en profondeur (symboles, sceaux, légendes, monogrammes, intentions, sens cachés) ;
- répondre aux questions non résolues ;
- surtout produire des hypothèses nouvelles et des faits inédits, sans répéter ce qui a déjà été dit.

En conséquence, l'HTR s'arrête au niveau mesuré : Kraken CATMuS, CER 3,1 % sur CATMuS. L'essai
sur les souscriptions a été interrompu. Une couche « connaissance de la littérature » est construite
(`karolin.knowledge`), avec quatre composants.

1. **Passe sur toute la littérature** (`scan`, 230 218 pages lisibles). Elle relève :
   - 1 723 passages de questions ouvertes, débats, anomalies signalées ou études à faire ;
   - 1 210 lectures de légendes sigillaires, soit 1 050 formes distinctes ;
   - 3 607 passages sur les monogrammes.

   Chaque passage porte sa publication, sa page et ses souverains candidats, nommés en fr, de, en,
   la et it. La précision des questions ouvertes est mesurée à 0,55 (IC 95 % 0,40–0,69) sur
   40 passages d'un test tiré après réglage. Une calibration de 40 passages a servi au réglage
   (`evaluation/knowledge/open_questions_gold.jsonl`). Ce registre sert à examiner des passages : ce
   n'est pas une liste de vérités.
2. **Contrôle de nouveauté** (`novelty`). Un énoncé est décomposé en souverains (toutes leurs
   formes), notions (lexique multilingue), années et mots rares. On cherche ensuite, dans toute la
   littérature, les passages qui réunissent ces éléments. Trois verdicts sont possibles, toujours
   relatifs au corpus lu : `deja_formule_probable`, `partiellement_formule`,
   `non_trouve_dans_le_corpus_lu`. On ne dit jamais « inédit » dans l'absolu.
3. **Fouille de la mémoire exacte** (`patterns`), sur les 2 603 actes des éditions et les 2 443
   témoins. Elle produit trois sortes de candidats :
   - associations entre traits du formulaire ou du scellement, à l'intérieur de chaque émetteur
     (test de Fisher, correction BH, q < 0,01) ;
   - règles avec leurs exceptions nommées ;
   - débuts ou abandons d'un usage au cours d'un règne (probabilité d'absence < 10⁻³).

   Chaque candidat passe le contrôle de nouveauté, une première fois avec le souverain, puis comme
   règle générale. Contrôle de validité : la fouille retrouve seule l'apparition de *Romanorum*
   dans la titulature d'Otton II à partir de 981. Ce fait connu est bien classé
   `deja_formule_probable`.

   Premier résultat, déclaré tel quel : sur 130 candidats, 2 seulement ne sont pas trouvés dans le
   corpus lu. Avec des traits grossiers (formules repérées dans un texte d'OCR), les données
   redécouvrent surtout la diplomatique établie. L'inédit demandera des traits plus fins :
   - légendes empreinte par empreinte ;
   - structure des monogrammes ;
   - mains et personnel de chancellerie ;
   - textes alignés aux originaux ;
   - liens entre sceaux, monnaies et liturgie.
4. **Outils de l'étude** (API et MCP, 23 outils) : `novelty_check`, `open_questions`, `seal_legends`,
   `monogram_passages`, `pattern_candidates`.

Règle maintenue : un candidat n'est jamais présenté comme découverte. C'est une régularité mesurée
sur des enregistrements nommés, à relire et à confronter aux explications ordinaires : biais de
conservation, d'édition ou de catalogage, erreurs d'OCR.

## D-026 — Jeux de L2 audités exemple par exemple ; lecture fidèle étendue à la littérature (2026-12-07)

**Demande du commanditaire :** un jeu de qualité vérifiée, et une architecture qui réponde à la mission (D-025).

**Audit** (`karolin.training.audit`, `research/training/dataset_audit_sft_v2.json`). Tout est contrôlé, sans
échantillon : chacun des exemples de lecture fidèle, et chacun des 113 591 segments du corpus de CPT.

Ce que vérifie l'audit sur la lecture fidèle :
- la réponse est cohérente avec la preuve montrée ;
- la valeur concorde avec la mémoire exacte actuelle ;
- aucune fuite de témoin, de publication ou de formulation de test vers l'entraînement ;
- l'exemple n'est pas tronqué par la fenêtre ;
- la réponse tient dans le budget de génération ;
- il n'y a pas de doublon.

L'audit est lui-même testé par mutation (`tests/test_dataset_audit.py`) : chaque défaut injecté est détecté.

**Constats sur v1 :**
- 0 erreur de contenu.
- 1 563 réponses (refus « autre témoin », corrections de prémisse) dépassaient le budget de génération de 48 jetons de l'évaluation. Elles auraient été tronquées et comptées fausses. Le budget passe à 120 jetons ; la plus longue réponse de v2 en fait 113.
- Corpus : 0 erreur de partition ni de doublon entre partitions.
- Corpus, mesures :
  - 1,2 M césures de fin de ligne ;
  - 36 M suites d'espaces ;
  - 261 segments presque vides ;
  - 98 segments d'OCR illisible (lisibilité < 0,75).

  Ces défauts sont corrigés au chargement dans `l2_train` : la normalisation `clean_text` est la même que celle de l'audit, et les segments écartés sont comptés.

**Lecture fidèle v2** (`karolin-grounded-sft-v2`). Les 28 651 exemples de notices (25 963 d'entraînement, 2 688 d'évaluation) sont repris à l'identique. S'y ajoutent 7 200 exemples d'entraînement et 360 d'évaluation tirés de la littérature, en trois formes :
- `citation_litt` : retrouver le passage et la page d'un texte cité ;
- `extrait_litt` : citer mot pour mot la seule phrase qui parle d'un terme du domaine (sceau, monogramme, chancelier, légende…) ;
- `absent_litt` : s'abstenir quand la cible manque à tous les passages.

Construction :
- la réponse est une sous-chaîne exacte de la preuve, donc sans bruit d'étiquette ;
- les passages viennent des mentions de sceaux, légendes, monogrammes et questions ouvertes ;
- les pages d'OCR trop bruitées sont écartées (lisibilité < 0,85) ;
- la partition se fait par publication, la même que celle du corpus de CPT.

Résultat : 0 erreur à l'audit, et 500 jetons au plus, pour une fenêtre de 512.

**Architecture :**
- `karolin.inference.reader.read_literature` (outil MCP `ask_model_literature`) : le modèle lit des passages retrouvés par BM25, mis en forme comme à l'entraînement.
  - Une citation ne sort que si elle se trouve mot pour mot dans le passage désigné, avec la référence et la page exactes.
  - Sinon le système s'abstient.
- `l2_train` réduit seul le lot en cas de saturation mémoire : génération, puis micro-lots d'entraînement. Le repli est testé par une saturation simulée et consigné dans `adaptation`. Un défaut de mémoire ne fait donc plus perdre une session TPU obtenue après des heures de file d'attente.

## D-027 — L2 lancé sans mesure de débit préalable (2026-12-07, 18:37)

**Situation :** le noyau de mesure `karolin-l2-tpu` est resté 10 h 21 en file d'attente TPU Kaggle, de 08:16 à 18:37. Il n'a jamais tourné et n'a consommé aucun quota.

**Décision :** sur ordre du commanditaire (« relance le TPU, fait fonctionner, entraîne »), ce noyau a été supprimé pour libérer la file d'attente, et `karolin-l2-train` v1 a été soumis directement.

**Pourquoi l'ordre initial n'est plus nécessaire :** il était « mesurer, puis lancer ». Le risque qu'il couvrait est désormais couvert dans L2 lui-même (D-026) :
- le repli mémoire automatique réduit le lot de génération puis les micro-lots d'entraînement, et consigne chaque réduction dans `adaptation` ;
- le débit est journalisé tous les 10 pas (`tok_per_s`) ;
- le budget est plafonné à 3 h par `KAROLIN_BUDGET_H`.

**Garde-fous maintenus :**
- préflight PRÊT : test fumée du commit soumis, jeux prêts, modèle disponible, quota de 20 h ;
- aucune autre session TPU en parallèle.

## D-028 — Faille du vérificateur corrigée : V6 exigeant, V7 liaison énoncé–preuve, V8 type contrôlé (2026-12-07)

**Constat (audit du commanditaire).** `verifier.py` contrôlait l'existence d'une citation, jamais qu'elle prouve l'énoncé. Ainsi, « Louis VII scellait ses diplômes d'une bulle d'or à l'effigie de Charlemagne », de type `fait_documente`, avec pour seule preuve la citation « de », était **validé**. Ce vérificateur est exposé à Claude par MCP.

**Correction** (déterministe, sans modèle génératif) :
- **V6 exigeant.** Un fait documenté exige deux sources indépendantes.
- **V7, liaison énoncé–preuve.**
  - *Proposition structurée.* La valeur doit être exactement celle du champ dans la mémoire.
  - *Énoncé de citation* (`predicate: "cite"`). Il n'affirme rien d'autre que le texte cité.
  - *Énoncé libre :*
    - la citation fait au moins 4 mots ;
    - chaque nom propre, numéro de règne, identifiant et nombre de l'énoncé figure dans les citations, autant de fois. Les nombres ne viennent jamais d'un identifiant technique. L'attribution « Selon <auteur> (<année>) » est reconnue sur la fiche de la publication, mais un prénom isolé ne prouve rien ;
    - au moins 60 % des mots de contenu sont portés par la preuve ;
    - une négation exige la même négation, autant de fois, dans une même citation ;
    - une réfutation (« il n'est pas vrai que ») doit être citée.
- **V8, type contrôlé.**
  - Un fait documenté exige une source primaire (témoin, acte d'édition) ou une édition.
  - Une observation directe exige une région.
  - Un résultat expérimental exige un journal.
  - Une interprétation historiographique exige une publication.
  - Un marqueur modal impose le type hypothèse.

**Mesure** : banc de perturbations (`karolin.evaluation.perturbation_bench`, `evaluation/results/perturbation_bench.json`).
- *Composition.* 500 énoncés vrais par tirage : 250 champs de notice et 250 phrases de la littérature, dont une forme attribuée. Chacun a 5 variantes fausses : souverain substitué, date déplacée, lieu substitué, négation, citation sans rapport. Chaque variante garde une preuve qui existe réellement.
- *Résultat, sur 5 tirages* (graines 1364, 7, 2026, 99, 31) :
  - **0 variante fausse validée sur 12 182** ;
  - **0 faux rejet sur 3 552 énoncés vrais** ;
  - l'ancien contrôle (V1–V2) en aurait accepté environ 90 %.
- *Mise au point.* Quatre itérations ont été nécessaires, et chaque fuite a été corrigée à sa cause :
  - « non » d'une valeur pris pour la négation de l'énoncé ;
  - nom élidé ;
  - nombre accolé à des lettres ;
  - prénom d'auteur valant pour un nom de souverain ;
  - nombre trouvé dans un identifiant ;
  - comptes doublés par la double lecture des césures.
- *Autres contrôles.* Le banc d'inférence vérifiée est inchangé : 0 affirmation fausse sur 9 911, et B2 donne 3 124 réponses exactes et 1 096 abstentions. 13 tests du vérificateur passent, dont l'attaque de l'audit.

**Limite déclarée.** Les énoncés vrais du banc restent proches de leur citation. Le banc prouve que la faille est fermée, mais il ne mesure pas l'implication sur des paraphrases libres : c'est le rôle du contrôle appris (C3), entraîné sur des paires du domaine avec contre-exemples difficiles. Ce contrôle viendra en second étage, sans jamais affaiblir celui-ci.

Les énoncés du moteur de dossiers deviennent des énoncés de citation, plus honnêtes sur ce qu'ils affirment.

## D-029 — L2 v3 basculé du TPU v5e-8 vers le TPU v6e-8 (2026-12-08, vers 06:40 UTC)

**Constat.**
- Deux soumissions sur `TpuV5E8` n'ont jamais démarré : la mesure de débit est restée 10 h en file d'attente le 2026-12-07, puis L2 v3 plus de 7 h, de 23:25 à 06:40.
- Le quota TPU était intact (20 h sur 20), et l'API n'expose ni la position dans la file ni de motif.
- La documentation officielle de kaggle-cli (`docs/kernels.md`) liste les accélérateurs disponibles depuis septembre 2026, dont `TpuV6E8`.
- Kaggle n'admet qu'une session TPU en lot à la fois : « Maximum batch TPU session count of 1 reached ».

**Décision.**
- Sur ordre du commanditaire (« lance l'entraînement TPU, débrouille-toi »), `arsenegomez/karolin-l2-train`, encore en file d'attente (statut vérifié juste avant), a été supprimé, sans aucun quota consommé.
- Le même noyau a été soumis sous le nom `arsenegomez/karolin-l2-train-v6e` sur `TpuV6E8`.
- Son code est copié octet pour octet de celui testé (sha256 279a53cc…) : 8 appareils, maillage 2×4, aucune hypothèse propre au v5e. Le v6e-8 offre 32 Go par puce, contre 16 pour le v5e-8.

**Repli.** Si le v6e-8 reste lui aussi longtemps en file d'attente, `kaggle/l2_train` (v5e-8) est resoumis : son préflight est inchangé.

## D-030 — L2 v3 ramené sur le TPU v5e-8, délai de session plafonné à 9 h (2026-12-08, 18:02 UTC)

**Constat.** `karolin-l2-train-v6e` est resté 11 h 20 en file sans démarrer. Recherche des signalements publics (sept.–oct.
2026) : un ticket de kaggle-cli (issue 18 du dépôt TranBaDat2607/claude-code-kaggle-grandmaster) rapporte une réponse
du personnel Kaggle selon laquelle il n'y a « no v6e capacity » ; le v5e-8 y a démarré après 12 h 49 de file ; un
plafond de session TPU d'environ 9 h y est mentionné (non documenté officiellement). Le défaut d'image Docker figée
(issue Kaggle/kaggle-cli 1197, corrigé par la PR 1219) ne nous concerne pas : CLI 2.2.5, `docker_image` vide vérifié.

**Décision.** Suppression de la demande v6e (aucun quota consommé), resoumission de `kaggle/l2_train` (même code,
sha256 279a53cc…, préflight PRÊT) sur `TpuV5E8`, avec `-t 32400` (nouvelle clé `max_session_hours` du préflight).
Le budget interne reste 8,0 h et les points de contrôle toutes les 30 min limitent toute perte à l'intervalle courant.
D-029 est donc révisée : le v6e-8 n'était pas une voie plus rapide.

**Sources.** github.com/TranBaDat2607/claude-code-kaggle-grandmaster/issues/18 ; github.com/Kaggle/kaggle-cli/issues/1197 ;
github.com/Kaggle/kaggle-cli/pull/1219 (signalements d'utilisateurs, pas une documentation Kaggle).


## D-031 — Données lourdes restaurées ; règle de quota GPU ; couche de corrections ; L2 en repli GPU (2026-12-08, soir)

**Restauration.** Les cinq jeux privés de sauvegarde (`karolin-backup-{models,sem-index,knowledge-db,data,literature}`)
ont été téléchargés et leurs empreintes SHA-256 vérifiées. Ils ont été restaurés dans `models/`, `data/` et
`knowledge/karolin.db`. Les tests passent sur la vraie mémoire.

**Quota GPU.** L'API Kaggle annonce 6 h de GPU par semaine (21 600 s), alors que la page du compte en affiche 30.
Le préflight retient le reste donné par l'API. Le total déclaré (`KAROLIN_GPU_TOTAL_H`) n'est admis que pour un noyau
qui remplit les deux conditions suivantes :
- il déclare `resumable: true` ;
- il fait des points de contrôle toutes les 30 min au plus.

Si le vrai plafond est celui de l'API, une coupure ne perd alors que l'intervalle courant.

**Corrections.** Le catalogue (instantané du site) n'est jamais modifié. Les corrections d'attribution vivent dans
`data/corrections/seal_types.json`. Chacune garde la valeur d'origine, la preuve paginée, les objections et ce qui
reste à vérifier. Elles sont appliquées à la mémoire par `karolin.kb.corrections`, de manière idempotente, avec un
refus si l'original a changé.

C-001 : le sceau Douët d'Arcq n° 30 (« Rodolphe, roi de Bourgogne », 21 juin 932) est attribué à **Raoul, roi des
Francs**, et rapproché du témoin BNF-BOURG76-13. Statut : inférence forte, à confirmer dans Dufour 1978 et Dalas 1991.

**L2 en repli GPU.** `kaggle/l2_gpu` reprend le protocole du noyau TPU, avec des fonctions identiques vérifiées par
test AST. Il entraîne en QLoRA 4 bits sur un T4, avec des points de contrôle toutes les 20 min et une reprise vérifiée
par l'empreinte de l'adaptateur. Il a été testé sur CPU avec Qwen3-0.6B : arrêt simulé, puis reprise jusqu'aux mesures
après.

Avant toute longue session, une sonde (`kaggle/l2_gpu_probe`, budget 0,3 h) mesure le débit réel. Elle tient dans le
reste annoncé par l'API (1,45 h).

**Pourquoi.** La consigne « tout ce qui peut passer sur les 25 h de GPU passe » appelle deux choses :
- un chemin GPU qui ne dépende pas de la file TPU ;
- une garantie de fonctionnement absolue. D'où le test réel court sur GPU avant la session longue.

## D-032 — Tout le contenu du bucket et du site entre dans la mémoire et dans le corpus (2026-12-08, soir)

**Demande.** Le commanditaire exige que chaque sceau, type de sceau, monogramme, acte, formule, souscription, forme et
biographie soit connu et compris. Il rappelle aussi que toutes les images sont dans le bucket R2.

**Constats.**
- Le bucket contient 698 objets absents du manifeste :
  - 44 dossiers d'images sans aucune notice, ni dans l'instantané ni sur le site relu le 2026-12-08 ;
  - des vues supplémentaires de 9 actes catalogués ;
  - l'archive complète du site (2026-11-20, 52 Go) ;
  - une boîte aux lettres, non ouverte.
- L'archive contient `textes.js` : textes latins établis et traductions françaises de 321 actes, avec édition, état et
  remarques. Le site en ligne ne le sert plus, et la mémoire n'en avait rien.
- Les rubriques suivantes de l'instantané n'étaient pas versées dans la mémoire : trésors, effigies, souscriptions de
  K 2 n° 3 avec biographies, articles, maires du palais, éditions.

**Décisions.**
1. `kb/act_texts` lit la seule entrée `textes.js` de l'archive par requêtes partielles en lecture (CRC vérifié) et la
   verse dans la table `act_text`. `kb/site_extras` verse les rubriques du site dans `site_entry`, avec index plein
   texte ; les cadres des souscriptions deviennent des régions. Nouveaux outils MCP : `act_texts`, `site_knowledge`.
2. Les images sans notice sont recensées (`research/vision/r2_hors_catalogue.json`), sans attribution inventée.
3. Corpus v2 = v1, plus :
   - les textes d'actes et les fiches du site (priorité 0) ;
   - l'attribution de la mémoire dans les fiches Douët, corrections comprises ;
   - toute page de la littérature où le balayage trouve un passage sigillaire, une légende ou un monogramme, portée au
     moins au palier `pertinent` (194 pages).
   Le L2 en file sur TPU garde le corpus v1 (code et données testés). Le v2 servira à la session suivante.
4. Examen par cœur (`training/exam_par_coeur`) : sceaux, souverains, souscriptions, textes d'actes, trésors, avec
   10 % des entités tenues hors supervision. Matrice de couverture par souverain
   (`research/knowledge/coverage_matrix.json`) : chaque case vide est nommée.

**Limite assumée.** « Compris » ne se mesure pas par un comptage. La matrice dit ce qui est présent. L'examen dit ce
qui est restitué. Les bancs d'explication et de découverte restent à étendre au symbolisme des sceaux.
