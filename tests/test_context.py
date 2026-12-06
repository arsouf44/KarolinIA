"""Contexte d'une occurrence : formule dans un acte ou commentaire de l'éditeur (cas réels)."""
from karolin.epistemic.context import classify


def _cls(text, needle, edition=True, back=80):
    i = text.index(needle)
    return classify(text, i, i + len(needle), edition=edition, clause=(max(0, i - back), i + len(needle)))["class"]


BOUQUET_HEADNOTE = ("Archican- cellarii et No- tarii, Ex Schedis Jac. Sirmondi. An. 892. 674 LUDOVICI REGIS PROVINCIA, etc. "
                    "Archicancellarios habuit Barnoinum et Alexandrum Viennenses Archiepiscopos , atque Ragenfredum. "
                    "Arnulfus Cancellarius seu Notarius jussu Imperatoris quedam Diplomata recognovit. Barnoinus Notario "
                    "usus est Warimaldo et Arnulfo.\nLUDOVICI REGIS PROVINCIAE DIPLOMATA.\nI. Villas concedit Ecclesiae "
                    "Lugdunensi.\nIn nomine sanctae et individuae Trinitatis, Ludovicus divina ordinante providentia Rex.")
ACT_END = ("manu propria subterfirmavimus, et anuli nostri impressione signari jussimus. Signum Ludovici serenissimi "
           "Imperatoris. Durandus Diaconus ad vicem Helisachar recognovit. Data vi Idus Decembris, anno Christo "
           "propitio secundo Imperii domini Ludovici piissimi Augusti, Indictione x. Actum Aquisgrani palatio.")


def test_editor_headnote_is_not_a_formula():
    assert _cls(BOUQUET_HEADNOTE, "recognovit") == "commentaire_editorial"


def test_formula_in_act_eschatocol():
    assert _cls(ACT_END, "recognovit") == "formule_dans_acte"


def test_running_head_does_not_make_editorial():
    t = "466 DIPLOMATA Anscharius Presbyter ad vicem Hludovici recognovit. Data: regnante gloriosissimo Rege, Indict. vii. Actum Tolosa."
    assert _cls(t, "recognovit", back=50) == "formule_dans_acte"


def test_secondary_citation_in_modern_study():
    t = ("Norbert remplit quelque temps les fonctions de chancelier après la mort de Wlfard, comme l'atteste cette formule : "
         "Nortbertus notarius post obitum magistri sui Wlfardi jussione regis recognovit.")
    assert _cls(t, "recognovit", edition=False) == "citation_secondaire"


def test_generic_manual_formula():
    t = "La souscription de chancellerie est ainsi conçue : N. notarius ad vicem N. recognovi et subscripsi ; dans la ruche"
    assert _cls(t, "recognovi", edition=False) == "formule_generique"


def test_apparatus_variant():
    t = "Corrigez Rorico. — (h) relegit B. — (i) Corrigez peut-être"
    assert _cls(t, "relegit", back=6) == "apparat_critique"
