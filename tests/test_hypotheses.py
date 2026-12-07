"""Mise à l'épreuve des hypothèses : lecture des années, résolution des émetteurs, traits composés."""
import pytest

from karolin.knowledge import hypotheses as H
from karolin.knowledge import patterns as P


@pytest.mark.parametrize("dating,year", [
    ("data quarto idus januarii, anno incarnationis domini nongentesimo quadra- gesimo primo, indictione", 941),
    ("actum lauduni publice, anno incarnati verbi millesimo xlii, et regni henrici regis xii.", 1042),
    ("anno incarnationis domini millesimo nonagesimo secundo, indict. xv.", 1092),
    ("anno dominice incarnationis DCCCCLXXXiii , indictione xi", 983),        # le « i » d'indictione n'est pas lu
    ("Actum anno incarnationis Domini M°C°XX°, regni nostri anno XII", 1120),
    ("anno abincarnacione Domini millesimo ducentesimo decimonono, tercio", 1219),
    ("anno incarnationis D. N. J. C. DCCCXL, indictione", 840),
    ("Actum Meleduni anno Domini M° c\" xc° octavo", 1198),
    ("Actum Parisius, anno incarnati Verbi M° C° nonagesime primo , mense", 1191),
])
def test_incarnation_years(dating, year):
    assert P.year_and_source(dating, "") == (year, "incarnation")


@pytest.mark.parametrize("dating", [
    "anno dominice incarnationis dcccclll, regni vero domni ottonis",      # chiffre mal formé
    "anno domini mccxx1x, mense aprili",                                   # chiffre arabe collé
    "anno dominicae incarnationis m[vji, indictione iui",                  # fragment illisible
    "incarnati verbi millesimo ccntesimo nonagesimo secundo, regni",       # mot-nombre abîmé
])
def test_abstains_on_doubtful_numerals(dating):
    assert P.year_and_source(dating, "")[0] is None


def test_running_head_year_is_flagged():
    assert P.year_and_source("Data vii idus martii", "DIPLOMATA II. An. 840. An. 840.") == (840, "titre_courant")


class _Con:
    def __init__(self, sovs, pub_sov=()):
        self.sovs, self.pub_sov = sovs, pub_sov

    def execute(self, sql, *a):
        return iter(self.sovs if "FROM sovereign" in sql else self.pub_sov)


def test_issuer_resolution_by_year_and_neighbours():
    con = _Con([("charles2", "Charles II", "840 – 877"), ("charles3", "Charles III", "898 – 922"),
                ("charlemagne", "Charlemagne", "768 – 814")])
    acts = [{"id": "a", "publication_id": "p", "seq": 1, "issuer": "karolus@p", "year": 850},
            {"id": "b", "publication_id": "p", "seq": 2, "issuer": "karolus@p", "year": None},
            {"id": "c", "publication_id": "p", "seq": 3, "issuer": "karolus@p", "year": 856},
            {"id": "d", "publication_id": "q", "seq": 1, "issuer": "karolus@q", "year": None}]
    P.resolve_issuers(con, acts, pub_sov={})
    assert acts[0]["issuer"] == "charles2" and acts[0]["issuer_par"] == "annee"
    assert acts[1]["issuer"] == "charles2" and acts[1]["issuer_par"] == "voisinage"
    assert acts[3]["issuer"] == "karolus@q" and set(acts[3]["issuer_candidats"]) == {"charles2", "charles3", "charlemagne"}


def test_trait_syntax_and_guards():
    pred, where, desc = H.compile_trait("corrob_anulo & !re:sigill")
    r = {"features": {"corrob_anulo"}, "text": "anuli nostri impressione signari jussimus"}
    assert pred(r) and "non" in desc
    assert not pred({"features": {"corrob_anulo"}, "text": "sigillo nostro"})
    with pytest.raises(H.TraitError):
        H.compile_trait("re:(a+)+b")
    with pytest.raises(H.TraitError):
        H.compile_trait("a & b | c")
    p2, _, _ = H.compile_trait("re:Gratia Dei")      # casse et diacritiques indifférents
    assert p2({"features": set(), "text": "karolus gratia dei rex"})


def test_statistics_helpers():
    assert H.wilson(0, 0) is None
    lo, hi = H.wilson(19, 20)
    assert 0.7 < lo < 0.8 and hi > 0.99
    assert 0.2 < H.min_detectable(50, 50) < 0.3


def test_units_then_decimo_and_day_number():
    assert P.year_and_source("anno domini .m\".cc\". septimo decimo, mense martio", "")[0] == 1217
    assert P.year_and_source("anno domini millesimo ducentesimo, tercio die marcii", "")[0] == 1200
    assert P.year_and_source("incarnationis domini dcccci.viiii *, xii. kal.", "")[0] is None


def test_canonical_names():
    assert P.canon_name("Hludowici") == P.canon_name("Hludovici") == P.canon_name("HLVDOVVICI")
    assert P.canon_name("Uuilligisi") == P.canon_name("Willigisi")
    pred, _, _ = H.compile_trait("superieur:Willigisi")
    assert pred({"features": {"superieur:" + P.canon_name("Uuilligisi")}, "text": ""})


def test_seal_legend_features():
    def feats(legend, desc=""):
        raw = legend
        leg = H.re.sub(r"\s+", " ", H.re.sub(r"[·:•⁝,;]|(?<=\w)\.(?=\s|$)", " ", H.fold(legend))).strip()
        fields = {"legende": leg, "brut": raw, "description": H.fold(desc)}
        return {k for k, (f, rx) in H.SEAL_RE.items() if rx.search(fields[f])}
    f = feats("LVDOVICVS · DĪ · GRĀ · FRANCORVM · REX", "Un roi assis sur un trône à têtes de lions, sceptre fleurdelisé")
    assert {"leg_dei_gratia", "leg_francorum_avant_rex", "leg_abreviations", "img_trone", "img_lions", "img_sceptre"} <= f
    assert "leg_gratia_dei" not in f
    f = feats("† KAROLVS GRATIA DI· REX")
    assert {"leg_gratia_dei", "leg_croix_initiale"} <= f and "leg_dei_gratia" not in f
    assert "leg_xpe" in feats("† XPE PROTEGE HLVDOVVICVM IMPERATORE")
