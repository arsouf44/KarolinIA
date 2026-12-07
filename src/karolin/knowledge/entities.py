"""Reconnaissance des souverains et des thèmes dans un texte (fr, de, en, la, it).

Les formes de nom sont écrites à la main pour chaque souverain, avec l'épithète ou le numéro qui
lève l'ambiguïté. Un prénom nu ambigu (Charles, Louis, Lothaire, Jean…) n'est jamais rattaché à un
souverain. La numérotation allemande diffère de la française (Karl III. = Charles le Gros, Ludwig II.
= Louis II d'Italie) : les formes allemandes passent par l'épithète, pas par le numéro. Les
rattachements restent des **candidats** : un passage où plusieurs souverains sont nommés les porte
tous. Le texte est comparé replié (minuscules, sans diacritiques).
"""
from __future__ import annotations

import re
import unicodedata

# id → formes (avant repliement). Une forme courte et ambiguë n'apparaît jamais seule.
SOVEREIGN_FORMS: dict[str, list[str]] = {
    "childeric1": ["Childéric Ier", "Childerich I.", "Childeric I", "Childirici"],
    "childebert1": ["Childebert Ier", "Childebert I."],
    "clotaire1": ["Clotaire Ier", "Chlothar I.", "Chlotar I.", "Clothar I"],
    "clotaire2": ["Clotaire II", "Chlothar II.", "Chlotar II.", "Clothar II", "Chlotharius II"],
    "dagobert1": ["Dagobert Ier", "Dagobert I.", "Dagobert I "],
    "clovis2": ["Clovis II", "Chlodwig II.", "Chlodovech II", "Chlodoveus II"],
    "clotaire3": ["Clotaire III", "Chlothar III.", "Clothar III"],
    "childeric2": ["Childéric II", "Childerich II.", "Childeric II"],
    "thierry3": ["Thierry III", "Theuderich III.", "Theuderic III", "Theodericus III"],
    "clovis4": ["Clovis IV", "Clovis III", "Chlodwig III.", "Chlodwig IV."],
    "childebert4": ["Childebert IV", "Childebert III", "Childebert III."],
    "chilperic2": ["Chilpéric II", "Chilperich II.", "Chilperic II"],
    "thierry4": ["Thierry IV", "Theuderich IV.", "Theuderic IV"],
    "childeric3": ["Childéric III", "Childerich III.", "Childeric III"],
    "pepin": ["Pépin le Bref", "Pepin le Bref", "Pippin der Jüngere", "Pippin dem Jüngeren", "Pippins des Jüngeren",
              "Pippin der Kurze", "Pippin the Short", "Pepin the Short", "Pépin III", "Pippin III."],
    "carloman1": ["Carloman Ier", "Karlmann I.", "Carloman I", "frère de Charlemagne"],
    "charlemagne": ["Charlemagne", "Karl der Große", "Karl der Grosse", "Karls des Großen", "Karls des Grossen",
                    "Karl dem Großen", "Karl den Großen", "Carolus Magnus", "Karolus Magnus", "Charles the Great",
                    "Carlo Magno", "Carlomagno"],
    "louis1": ["Louis le Pieux", "Louis le Débonnaire", "Ludwig der Fromme", "Ludwigs des Frommen",
               "Ludwig dem Frommen", "Ludwig den Frommen", "Louis the Pious", "Ludovicus Pius", "Hludowicus Pius",
               "Lodovico il Pio", "Ludovico il Pio"],
    "charles2": ["Charles le Chauve", "Karl der Kahle", "Karls des Kahlen", "Karl dem Kahlen", "Karl den Kahlen",
                 "Charles the Bald", "Carolus Calvus", "Karolus Calvus", "Carlo il Calvo"],
    "louis2": ["Louis le Bègue", "Louis II le Bègue", "Ludwig der Stammler", "Ludwigs des Stammlers",
               "Louis the Stammerer", "Ludovicus Balbus"],
    "louis3": ["Louis III de France", "Louis III (879", "Louis III et Carloman", "Ludwig III. von Westfranken"],
    "carloman2": ["Carloman II", "Karlmann II.", "Louis III et Carloman"],
    "charles-gros": ["Charles le Gros", "Karl der Dicke", "Karls des Dicken", "Karl dem Dicken", "Charles the Fat",
                     "Carolus Crassus", "Karl III. der Dicke"],
    "eudes": ["roi Eudes", "König Odo", "Odo von Paris", "Odo of Paris", "Odo rex", "Eudes Ier"],
    "charles3": ["Charles le Simple", "Charles III le Simple", "Karl der Einfältige", "Karls des Einfältigen",
                 "Charles the Simple", "Carolus Simplex"],
    "robert1": ["Robert Ier", "Robert I. von Westfranken", "Robert I of France"],
    "raoul": ["roi Raoul", "Raoul de Bourgogne", "Rudolf von Burgund (Westfranken)", "Rudolph of Burgundy",
              "Raoul (923"],
    "louis4": ["Louis IV d'Outremer", "Louis d'Outremer", "Ludwig IV. der Überseeische", "Ludwig der Überseeische",
               "Louis IV of France", "Louis from Overseas", "Ludovicus Transmarinus"],
    "lothaire": ["Lothaire (954", "Lothaire de France", "roi Lothaire", "Lothar von Westfranken",
                 "Lothair of France", "Lothaire, fils de Louis IV"],
    "louis5": ["Louis V", "Louis le Fainéant", "Ludwig V. der Faule", "Louis the Sluggard"],
    "lothaire1": ["Lothaire Ier", "Lothar I.", "Lothair I", "Lotharius I", "Kaiser Lothar"],
    "pepin-aq": ["Pépin Ier d'Aquitaine", "Pippin I. von Aquitanien", "Pepin I of Aquitaine"],
    "lothaire2": ["Lothaire II", "Lothar II.", "Lothair II", "Lotharius II"],
    "louis-germ": ["Louis le Germanique", "Ludwig der Deutsche", "Ludwigs des Deutschen", "Ludwig dem Deutschen",
                   "Ludwig den Deutschen", "Louis the German", "Ludovicus Germanicus"],
    "louis-jeune": ["Ludwig der Jüngere", "Ludwigs des Jüngeren", "Ludwig dem Jüngeren", "Louis the Younger",
                    "Louis III le Jeune", "Louis le Jeune (876"],
    "carloman-bav": ["Carloman de Bavière", "Karlmann von Bayern", "Karlmann (876", "Carloman of Bavaria"],
    "zwentibold": ["Zwentibold", "Zuentibold", "Swentibold"],
    "louis2-it": ["Louis II d'Italie", "Louis II le Jeune (empereur)", "Ludwig II. (Italien)", "Ludwig II. von Italien",
                  "Louis II of Italy", "Ludovico II"],
    "arnulf": ["Arnulf de Carinthie", "Arnoul de Carinthie", "Arnulf von Kärnten", "Arnulf of Carinthia",
               "Arnolfo di Carinzia", "Kaiser Arnulf", "König Arnulf"],
    "louis-enfant": ["Louis l'Enfant", "Ludwig das Kind", "Ludwigs des Kindes", "Louis the Child"],
    "conrad1": ["Conrad Ier", "Konrad I.", "Conrad I of Germany"],
    "pepin2-aq": ["Pépin II d'Aquitaine", "Pippin II. von Aquitanien", "Pepin II of Aquitaine"],
    "charles-prov": ["Charles de Provence", "Karl von der Provence", "Charles of Provence"],
    "boson": ["Boson de Provence", "Boson de Vienne", "roi Boson", "Boso von Vienne", "Boso of Provence"],
    "louis-aveugle": ["Louis l'Aveugle", "Ludwig der Blinde", "Louis the Blind", "Louis III l'Aveugle"],
    "rodolphe1-bg": ["Rodolphe Ier de Bourgogne", "Rudolf I. von Burgund", "Rudolf I of Burgundy"],
    "conrad-bg": ["Conrad le Pacifique", "Konrad von Burgund", "Konrad der Friedfertige", "Conrad of Burgundy"],
    "rodolphe3-bg": ["Rodolphe III de Bourgogne", "Rudolf III. von Burgund", "Rudolph III of Burgundy"],
    "hugues": ["Hugues Capet", "Hugo Capet", "Hugh Capet", "Ugo Capeto"],
    "robert2": ["Robert le Pieux", "Robert II le Pieux", "Robert II (996", "Robert der Fromme", "Robert the Pious"],
    "henri1": ["Henri Ier de France", "Henri Ier (1031", "roi Henri Ier", "Heinrich I. von Frankreich", "Henry I of France"],
    "philippe1": ["Philippe Ier", "Philipp I. von Frankreich", "Philip I of France"],
    "louis6": ["Louis VI", "Louis le Gros", "Ludwig VI.", "Louis the Fat"],
    "louis7": ["Louis VII", "Ludwig VII.", "Louis le Jeune"],
    "offa": ["Offa de Mercie", "Offa of Mercia", "Offa von Mercien", "King Offa", "roi Offa"],
    "edgar": ["Edgar le Pacifique", "King Edgar", "Edgar the Peaceful"],
    "otton2": ["Otton II", "Otto II.", "Otto II "],
    "l1": ["Philippe Auguste", "Philippe II Auguste", "Philipp II. August", "Philip Augustus", "Filippo Augusto"],
    "l2": ["Louis VIII", "Ludwig VIII."],
    "l3": ["Louis IX", "saint Louis", "Saint Louis", "Ludwig IX.", "Ludwig der Heilige", "Louis the Saint"],
    "l4": ["Philippe III", "Philippe le Hardi", "Philipp III.", "Philip the Bold"],
    "l5": ["Philippe le Bel", "Philippe IV", "Philipp IV.", "Philipp der Schöne", "Philip the Fair"],
    "l6": ["Louis X", "Louis le Hutin", "Ludwig X."],
    "l7": ["Jean Ier le Posthume", "Jean le Posthume", "Johann I. (Frankreich)"],
    "l8": ["Philippe V", "Philippe le Long", "Philipp V."],
    "l9": ["Charles IV le Bel", "Charles IV de France", "Karl IV. von Frankreich"],
    "l10": ["Philippe VI", "Philippe de Valois", "Philipp VI."],
    "l11": ["Jean II le Bon", "Jean le Bon", "Johann II. (Frankreich)", "John II of France"],
    "l12": ["Charles V le Sage", "Charles le Sage", "Karl V. von Frankreich", "Charles V of France"],
    # reines (sceaux des reines : Nielen)
    "bertrade-laon": ["Bertrade de Laon", "Berthe au grand pied", "Bertrada"],
    "hildegarde": ["reine Hildegarde", "Königin Hildegard", "Hildegarde, épouse de Charlemagne"],
    "fastrade": ["Fastrade", "Fastrada"],
    "ermengarde-hesbaye": ["Ermengarde de Hesbaye", "Irmingard"],
    "judith": ["Judith de Bavière", "impératrice Judith", "Kaiserin Judith", "Empress Judith"],
    "ermentrude": ["Ermentrude d'Orléans", "reine Ermentrude", "Königin Irmintrud"],
    "richilde": ["Richilde de Provence", "impératrice Richilde", "reine Richilde"],
    "gerberge-saxe": ["Gerberge de Saxe", "Gerberga von Sachsen"],
    "emma-italie": ["Emma d'Italie", "Emma von Italien"],
    "constance-arles": ["Constance d'Arles", "Konstanze von Arles"],
    "anne-kiev": ["Anne de Kiev", "Anna von Kiew", "Anne of Kiev"],
    "bertrade-montfort": ["Bertrade de Montfort"],
    "adelaide-savoie": ["Adélaïde de Savoie", "Adelheid von Savoyen"],
    "alienor": ["Aliénor d'Aquitaine", "Eleonore von Aquitanien", "Eleanor of Aquitaine"],
    "adele-champagne": ["Adèle de Champagne", "Adela of Champagne"],
    "isabelle-hainaut": ["Isabelle de Hainaut", "Isabella of Hainaut"],
    "ingeburge": ["Ingeburge de Danemark", "Ingeburge", "Ingeborg von Dänemark"],
    "blanche-castille": ["Blanche de Castille", "Blanka von Kastilien", "Blanche of Castile"],
    "marguerite-provence": ["Marguerite de Provence", "Margarete von der Provence", "Margaret of Provence"],
    "jeanne-navarre": ["Jeanne de Navarre", "Johanna von Navarra", "Joan of Navarre"],
    "jeanne-evreux": ["Jeanne d'Évreux", "Johanna von Évreux", "Jeanne d'Evreux"],
    "jeanne-bourbon": ["Jeanne de Bourbon"],
}

TOPICS: dict[str, str] = {
    "sceau": r"\b(sceau|sceaux|sigill\w*|siegel\w*|seal|seals|sealing|bulle|bulla|bullae|matrice\w*|typar\w*|empreinte\w*|contre-sceau\w*|rucksiegel\w*|contrasigill\w*|sigillo|sigilli)\b",
    "legende": r"\b(legende\w*|umschrift\w*|legend|legends|inscription\w*|titulature\w*|titulatur\w*|leggenda)\b",
    "monogramme": r"\b(monogram\w*|monogramme\w*|monogramm\w*|monogramma\w*|vollziehungsstrich\w*|trait d'achevement)\b",
    "chrisme": r"\b(chrism\w*|chrismon\w*|chrisme\w*|invocation figuree)\b",
    "recognition": r"\b(ruche\w*|rekognition\w*|recognition\w*|recognitio\w*|notarszeichen|signum recognitionis|recognovi)\b",
    "souscription": r"\b(souscription\w*|subskription\w*|subscription\w*|unterfertigung\w*|signum manus|subscripsi)\b",
    "chancellerie": r"\b(chancel\w*|kanzl\w*|chancery|notaire\w*|notar\w*|referendar\w*|referendaire\w*|cancellari\w*|archicapellan\w*|erzkapellan\w*)\b",
    "intaille": r"\b(intaille\w*|intaglio\w*|gemme\w*|camee\w*|cameo\w*|cristal de roche|bergkristall\w*|rock crystal|glyptique\w*|glyptik)\b",
    "iconographie": r"\b(buste\w*|portrait\w*|couronne\w*|sceptre\w*|globe|trone\w*|majeste|lauree?s?|diademe\w*|krone\w*|zepter\w*|thron\w*|herrscherbild\w*|bust|crown|crowns|throne|fleur de lys|fleurs de lis|lilie\w*)\b",
    "formulaire": r"\b(formul\w*|arenga\w*|preambule\w*|invocatio\w*|intitulatio\w*|datatio\w*|corroboratio\w*|eschatocol\w*|protocole\w*|dispositif)\b",
    "acte": r"\b(diplome\w*|chartes?|actes? royaux|acte royal|precepte\w*|praecept\w*|urkunde\w*|diplom\w*|charters?|privileg\w*)\b",
    "authenticite": r"\b(faux|fausse\w*|falsch\w*|falsifikat\w*|falsification\w*|forger\w*|forged|interpol\w*|pseudo-original\w*|nachzeichnung\w*|spurious|spurium)\b",
}

# Indices (texte replié), par catégorie : question ouverte, débat, anomalie signalée, étude à faire.
CUES: dict[str, list[str]] = {
    "question_ouverte": [
        r"\breste(?:nt)? (?:encore |toujours |donc |pourtant )?(?:a (?:expliquer|elucider|determiner|etablir|demontrer|prouver|identifier|savoir)|obscur\w*|inexpliqu\w*|enigmatique\w*|incertain\w*|ouvert\w*|mysterieu\w*|hypothetique\w*|sans (?:explication|reponse)|inconnu\w*)",
        r"\bdemeure(?:nt)? (?:encore |toujours )?(?:obscur\w*|mysterieu\w*|enigmatique\w*|inexpliqu\w*|incertain\w*|ouvert\w*|inconnu\w*|sans (?:explication|reponse)|une enigme|un mystere)",
        r"\b(?:on|nous) (?:en )?ignor(?:e|ons)\b",
        r"\bon ne (?:sait|connait) (?:pas|toujours pas|rien|guere|plus|pas encore)\b",
        r"\bnous ne (?:savons|connaissons) (?:pas|rien|guere)\b",
        r"\bquestion (?:non resolue|ouverte|irresolue|delicate|sans reponse)",
        r"\bproblem(?:e|es) (?:non resolu|irresolu|encore ouvert|delicat|insoluble|epineux)",
        r"\b(?:une |cette |l')enigme\b|\bmystere\b",
        r"\b(?:aucune|pas d') explication (?:satisfaisante|convaincante|n'a ete)|\bdifficile (?:a expliquer|d'expliquer)|\binexplicable\w*",
        r"\bbleibt (?:noch |weiterhin |bislang )?(?:offen|unklar|ungeklart|ratselhaft|fraglich|dunkel|unsicher|unbekannt)\b",
        r"\b(?:ist|sind) (?:noch |bis heute |weiterhin |bislang )?(?:ungeklart|unklar|ratselhaft|nicht geklart|nicht erklart|unbekannt)\b",
        r"\b(?:offene|ungeloste) (?:frage|probleme?)\b|\bratsel\w*|\bmuss offen bleiben|\blasst sich (?:nicht|kaum) (?:entscheiden|klaren|sagen|beantworten|erklaren)",
        r"\bremains? (?:still |largely |entirely )?(?:unclear|unknown|obscure|uncertain|open|a mystery|unresolved|unexplained|puzzling|enigmatic)\b",
        r"\b(?:is|are) (?:still |as yet )?(?:unclear|unknown|uncertain|unresolved|an open question)\b",
        r"\b(?:open|unresolved|vexed|unanswered) (?:question|problem|issue)s?\b|\bwe (?:do not|don't|cannot) know\b|\bit is (?:unclear|impossible to say|difficult to say)\b",
        r"\bhas (?:not |never )(?:yet )?been (?:explained|resolved|identified|satisfactorily)",
        r"\bresta(?:no)? (?:ancora )?(?:oscur\w*|incert\w*|apert\w*|da chiarire|irrisolt\w*|enigmatic\w*)|\bnon e (?:ancora )?chiaro|\bquestione (?:aperta|irrisolta)",
    ],
    "debat": [
        r"\bquestion (?:debattue|controversee|encore debattue|disputee|discutee)|\bfait (?:encore )?debat\b|\best (?:tres |encore )?(?:controverse|debattu)e?s?\b",
        r"\b(?:les avis|les opinions|les historiens|les erudits|les specialistes) (?:sont |restent )?(?:partages|divises|divergent)",
        r"\b(?:contre l'avis de|n'en deplaise a|a l'encontre de l'opinion|a l'encontre de ce qu)",
        r"\b(?:umstritten|kontrovers\w*|strittig\w*)\b|\b(?:gegen|entgegen) (?:der|die) (?:meinung|ansicht|auffassung)",
        r"\b(?:debated|disputed|controversial|contested)\b",
        r"\b(?:controvers[oaie]|dibattut[oaie])\b",
    ],
    "anomalie": [
        r"\b(?:il est |chose )?(?:curieux|etrange|singulier|surprenant|remarquable|etonnant) (?:que|de constater)|\bcurieusement\b|\bchose curieuse\b|\bfait (?:curieux|etrange|singulier|exceptionnel)",
        r"\b(?:anomalie\w*|irregularite\w*|unicum|hapax|singularite\w*|insolite\w*)\b|\b(?:seul|unique) (?:exemple|cas|exemplaire|temoin)\b|\baucun autre (?:exemple|cas|acte|sceau|diplome)",
        r"\b(?:merkwurdig\w*|auffallig\w*|auffallend\w*|eigenartig\w*|ungewohnlich\w*|singular(?:e|en|er|es)?|einzigartig\w*)\b|\b(?:einzige[nrs]?) (?:beispiel|fall|beleg)",
        r"\b(?:curiously|strangely|oddly|anomal\w*|unusual|surprisingly|puzzling|exceptional)\b|\bthe only (?:example|case|instance|surviving)",
        r"\bstran[oaie]\b|\bcurios[oaie]\b|\binsolit[oaie]\b",
    ],
    "etude_a_faire": [
        r"\b(?:merit\w*|meriterait|meriteraient|demanderait|demanderaient|necessiterait|appelle(?:rait)?) (?:une |d'etre |un |a lui seul une )?(?:etude|examen|enquete|recherche|approfondi|reexamen)",
        r"\breste(?:nt)? (?:encore |toujours )?a (?:etudier|faire|ecrire|editer|examiner|reprendre)|\bn'(?:a|ont) (?:pas |jamais |encore jamais |toujours pas )(?:encore )?ete (?:etudie|edite|examine|publie|exploite)\w*",
        r"\b(?:ware|bleibt) (?:noch )?(?:zu|naher zu) (?:untersuchen|prufen|klaren|erforschen)|\b(?:verdient|bedarf) (?:eine[rn]? )?(?:eigene[rn]? |genauere[rn]? )?(?:untersuchung|studie|prufung)",
        r"\b(?:deserves?|requires?|warrants?|merits?) (?:further |a (?:separate |closer |fuller )?)?(?:study|investigation|examination|research)|\bremains? to be (?:studied|investigated|examined|edited)",
    ],
}
OPEN_CUES = [p for ps in CUES.values() for p in ps]
CUE_RE = {k: re.compile("(?:" + "|".join(f"(?:{p})" for p in ps) + ")") for k, ps in CUES.items()}
OPEN_RE = re.compile("(?:" + "|".join(f"(?:{p})" for p in OPEN_CUES) + ")")
TOPIC_RE = {k: re.compile(v) for k, v in TOPICS.items()}
NEGATED = re.compile(r"\b(?:nicht|kein\w*|pas|point|guere|not|non|nie|jamais|never)\b(?:\s+\S+){0,2}\s*$")
CORE_TOPICS = {"sceau", "legende", "monogramme", "chrisme", "recognition", "souscription", "chancellerie", "intaille",
               "formulaire", "authenticite", "acte"}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _alias_regex():
    pairs = []
    for sid, forms in SOVEREIGN_FORMS.items():
        for f in forms:
            pairs.append((fold(f).strip(), sid))
    pairs.sort(key=lambda p: -len(p[0]))
    table: dict[str, set[str]] = {}
    for f, sid in pairs:
        table.setdefault(f, set()).add(sid)
    pat = "|".join(re.escape(f) for f in table)
    return re.compile(rf"(?<![a-z])(?:{pat})(?![a-z])"), table


ALIAS_RE, ALIAS_TABLE = _alias_regex()


def sovereigns_in(folded: str) -> set[str]:
    out: set[str] = set()
    for m in ALIAS_RE.finditer(folded):
        out |= ALIAS_TABLE.get(m.group(0).strip(), set())
    return out


def topics_in(folded: str) -> list[str]:
    return [k for k, r in TOPIC_RE.items() if r.search(folded)]
