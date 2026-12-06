"""Extraction acte par acte (karolin.acts.extract) : bornes, numéros, pièges d'OCR."""
from karolin.acts import extract as X

ACT1 = ("In nomine sanctae et individuae Trinitatis. Karolus divina propitiante clementia rex. Si petitionibus "
        "servorum Dei aurem accommodamus, regium morem exercemus et testamentum nostrum confirmamus. "
        + "Concedimus itaque villam nostram cum omnibus appendiciis suis perpetualiter possidendam. " * 4 +
        "Et ut haec auctoritas firmior habeatur, manu propria subterfirmavimus et anuli nostri impressione "
        "jussimus sigillari. Signum Karoli gloriosissimi regis. Herveus notarius ad vicem Fulconis recognovit. "
        "Data VII idus junii, indictione VI, anno VI regnante Karolo rege. Actum Compendio palatio. "
        "In Dei nomine feliciter. Amen.")
HEAD2 = "\n\nXLVII\n\n903, 5 juin. — Compiègne.\n\nCharles le Simple confirme les biens de l'abbaye.\n\n"
ACT2 = ("In nomine sancte et individue Trinitatis. Amen. Philippus Dei gratia Francorum rex. Noverint universi "
        "presentes pariter et futuri quod nos " + "concedimus et confirmamus ecclesie predicte omnia bona sua. " * 5 +
        "Quod ut perpetuum robur obtineat, sigilli nostri auctoritate confirmari precepimus. Actum Parisius, anno "
        "incarnati Verbi M C XC, astantibus in palatio nostro quorum nomina supposita sunt et signa. Signum comitis "
        "Theobaldi, dapiferi nostri. Signum Guidonis buticularii. Data vacante cancellaria.\n\n"
        "A. Original perdu.\n")


def test_bounds_and_fields():
    text = "Notice de l'éditeur.\n" + ACT1 + HEAD2 + ACT2
    st = X.starts(text)
    s1 = text.index("In nomine sanctae")
    assert s1 in st
    d0, e, how = X.find_end(text, s1, None)
    assert how == "amen" and text[:e].endswith("Amen.")
    assert "testamentum" in text[s1:e]          # « Amen » n'est pas lu dans « testamentum »


def test_capetian_signa_and_chancery_date():
    text = ACT2
    d0, e, how = X.find_end(text, 0, None)
    assert text[:e].rstrip().endswith("cancellaria.")
    assert "Signum Guidonis" in text[:e]
    assert "Original perdu" not in text[:e]


def test_next_invocation_amen_is_not_end():
    text = ACT1.replace("In Dei nomine feliciter. Amen.", "") + "\n\nIn nomine sancte et individue Trinitatis. Amen. Philippus"
    fe = X.find_end(text, 0, None)
    assert fe is None or "Philippus" not in text[:fe[1]]


def test_lowercase_data_is_not_a_dating_clause():
    assert not X.DATING.search("et pecunia data est ecclesie")
    assert X.DATING.search("Data VII idus junii")
    assert X.DATING.search("anno xv regni; actum Rome; feliciter amen")


def test_mid_sentence_in_dei_nomine_is_not_a_start():
    assert not X.INVOCATION2.search("ut in Dei nomine obtineat vigorem")
    assert X.INVOCATION2.search("\nIn Christi nomine Pippinus rex")


def test_numbers_reject_sigla_and_years():
    assert X.number_value("XLVII") == 47
    assert X.number_value("IIII") == 4
    assert X.number_value("C") is None          # sigle de manuscrit
    assert X.number_value("961") is None        # année
    assert X.number_value("LXIl") == 62         # OCR


def test_sequence_check_flags_outliers():
    acts = [{"number_value": v, "number_candidates": c} for v, c in
            [(1, [1]), (2, [2]), (40, [40, 3]), (4, [4]), (5, [5]), (2, [2])]]
    stats = __import__("collections").Counter()
    X.check_sequence(acts, stats)
    assert acts[2]["number_value"] == 3 and acts[2]["number_check"].startswith("corrigé")
    assert acts[5]["number_check"] == "hors séquence"
    assert acts[0]["number_check"] == acts[4]["number_check"] == "séquence"


def test_quality_flags_modern_contamination():
    q = X.quality("Le roi est dans la ville avec les comtes et la reine pour une fête de la cour.", "amen", True, True)
    assert "texte mêlé de commentaire (OCR ou mise en page)" in q["flags"]


def test_formula_segmentation_canonical_order():
    from karolin.acts.formulae import segment
    text = X.clean(ACT1)
    parts = [p["part"] for p in segment(text)]
    for need in ("invocation", "intitulation", "clauses_finales_et_corroboration", "souscription", "recognition",
                 "date_de_temps", "date_de_lieu", "apprecation"):
        assert need in parts, (need, parts)
    assert parts.index("invocation") < parts.index("intitulation") < parts.index("souscription") < parts.index("date_de_temps")
