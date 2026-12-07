"""Fouille de régularités et d'anomalies dans la mémoire exacte, pour produire des hypothèses nouvelles.

Rien n'est inventé : chaque candidat est une régularité **mesurée** sur des enregistrements nommés,
avec son test statistique, ses contre-exemples et le résultat du contrôle de nouveauté contre la
littérature lue. Il appartient ensuite à l'étude (modèle + Claude) de l'expliquer, de chercher les
explications ordinaires (biais de conservation, d'édition, de catalogage, OCR) et de la mettre à
l'épreuve.

Deux populations :
1. **Actes des éditions** (`edition_act`, 2 603 actes) : traits du formulaire repérés dans le texte
   (invocation, suscription, corroboration, recognition, date, sanctions, souscriptions des grands
   officiers…), émetteur (souverain de l'édition ou nom latin de la suscription), année estimée
   (année de l'Incarnation en chiffres romains, sinon année de l'en-tête de l'éditeur).
2. **Témoins Karolin** (`witness`, 2 443) : type d'acte, état et mode d'attache du sceau, tradition,
   support, monogramme, siècle, souverain.

Trois sortes de candidats :
- `association` : deux traits liés bien au-delà du hasard (test exact de Fisher, correction de
  Benjamini-Hochberg, q < 0,01, rapport ≥ 2 ou ≤ 0,5) dans une population ;
- `regle_et_exceptions` : un trait en implique un autre dans ≥ 90 % des cas (au moins 15 cas) ;
  les exceptions sont nommées une par une — c'est souvent là que se cache l'inédit (circonstance
  particulière, faux, autre main, autre usage) ;
- `bornes_chronologiques` : première et dernière attestation datée d'un trait chez un émetteur.

Usage : python -m karolin.knowledge.patterns [--novelty N]   → research/knowledge/pattern_candidates.json
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import re
import sqlite3
import time
from pathlib import Path

from karolin.knowledge.entities import fold

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "research" / "knowledge" / "pattern_candidates.json"

FORMULA_FEATURES: dict[str, tuple[str, str]] = {
    "inv_trinitas": (r"in nomine sanct\w* et individu\w* trinitat", "invocation « In nomine sanctae et individuae Trinitatis »"),
    "inv_dei_salvatoris": (r"in nomine domini dei (?:et )?salvatoris nostri", "invocation « In nomine Domini Dei et salvatoris nostri Iesu Christi »"),
    "inv_patris_filii": (r"in nomine patris et fili", "invocation « In nomine Patris et Filii »"),
    "intit_gratia_dei": (r"\b(?:dei|domini) gr[ae]ti?a\b|\bgratia dei\b", "suscription « Dei gratia »"),
    "intit_divina_favente": (r"divina favente clementia", "suscription « divina favente clementia »"),
    "intit_divina_propitiante": (r"divina propitiante clementia", "suscription « divina propitiante clementia »"),
    "intit_divina_ordinante": (r"divina ordinante providentia", "suscription « divina ordinante providentia »"),
    "intit_vir_inluster": (r"\bvir in?l+ust(?:er|ris)\b", "suscription « vir inluster »"),
    "intit_imperator_augustus": (r"imperator augustus", "titre « imperator augustus »"),
    "intit_rex_francorum": (r"\brex francorum\b|\bfrancorum rex\b", "titre « rex Francorum »"),
    "intit_romanorum": (r"\bromanorum\b", "titre « Romanorum »"),
    "arenga_si": (r"\bsi (?:erga|servorum|petitionibus|locis|ecclesiis|fidelium|liberalitatis|sacerdotum)\b", "arenga conditionnelle « Si… »"),
    "corrob_anulo": (r"\banul\w* nostr\w*", "corroboration par l'anneau (« anulo nostro »)"),
    "corrob_bulla": (r"\bbull\w* nostr\w*|\bbullare\b", "corroboration par la bulle"),
    "corrob_sigillum": (r"\bsigill\w* nostr\w*|\bnostri sigill\w*|\bsigilli nostri\b", "corroboration par le sceau (« sigillo nostro »)"),
    "corrob_manu_propria": (r"\bmanu propria\b|\bmanu nostra\b|\bmanus nostrae\b", "souscription de la main du souverain annoncée"),
    "corrob_nominis_karactere": (r"nominis nostri (?:k|c)ar[ae]ctere", "annonce du monogramme (« nominis nostri karactere »)"),
    "signum_formula": (r"\bsignum (?:domni |domini )?\w+ (?:gloriosissimi|serenissimi|invictissimi|piissimi|excellentissimi)", "formule « Signum … gloriosissimi/serenissimi … »"),
    "recog_ad_vicem": (r"\bad vicem\b|\bvice\b \w+ (?:archicapellan|archicancellar|cancellar)", "recognition « ad vicem »"),
    "recog_recognovi": (r"recognov\w*", "recognition « recognovi »"),
    "recog_subscripsi": (r"\bsubscrips\w*", "« subscripsi »"),
    "archicapellanus": (r"archicapellan\w*", "archichapelain nommé"),
    "archicancellarius": (r"archicancellari\w*", "archichancelier nommé"),
    "cancellarius": (r"\bcancellari\w*", "chancelier nommé"),
    "notarius": (r"\bnotari\w*", "notaire nommé"),
    "dat_incarnationis": (r"incarnation\w*|incarnacion\w*", "date par l'Incarnation"),
    "dat_indictione": (r"indiction\w*", "indiction"),
    "dat_regni": (r"\bregni\b|\bregnante\b|\bregnantis\b", "année de règne"),
    "dat_imperii": (r"\bimperii\b|\bimperante\b", "année d'empire"),
    "dat_feliciter_amen": (r"feliciter\.? amen", "« feliciter amen »"),
    "dat_in_dei_nomine": (r"in dei nomine", "« in Dei nomine »"),
    "data_per_manum": (r"\bdata? per manum\b", "« data per manum » (du chancelier)"),
    "astantibus": (r"\ba?d?stantibus\b", "« astantibus in palatio nostro »"),
    "grands_officiers": (r"\bdapifer\w*|\bbuticular\w*|\bcamerari\w*|\bconstabular\w*", "souscriptions des grands officiers"),
    "cancellaria_vacante": (r"vacante \w*\s*cancellari", "« vacante cancellaria »"),
    "sanction_anathema": (r"\banathem\w*|\bexcommunic\w*", "sanction spirituelle (anathème)"),
    "sanction_pecuniaire": (r"\blibras auri\b|\bauri (?:optimi|purissimi|cocti)\b|\bcompon\w+", "sanction pécuniaire"),
    "immunitas": (r"\bimmunitat\w*|\bemunitat\w*|\binmunitat\w*", "immunité"),
    "tuitio_mundeburdium": (r"\btuitio\w*|\bmundeburd\w*|\bmundiburd\w*", "protection (tuitio, mundeburdium)"),
    "palatium": (r"\bpalati\w*|\bpalaci\w*", "palais (actum in palatio…)"),
    "intercessor": (r"\binterventu\b|\bintercessione\b|\bpetitione\b|\bsuggestione\b", "intervention / pétition mentionnée"),
    "reine_nommee": (r"\bconiu[gn]\w* nostr\w*|\bregin\w* nostr\w*|\bcontectal\w*", "reine/épouse mentionnée dans l'acte"),
}
FEAT_RE = {k: re.compile(v[0]) for k, v in FORMULA_FEATURES.items()}
QUERY_WORDS = {
    "inv_trinitas": "invocation trinitatis", "inv_dei_salvatoris": "invocation salvatoris", "inv_patris_filii": "invocation patris filii",
    "intit_gratia_dei": "suscription gratia", "intit_divina_favente": "favente clementia", "intit_divina_propitiante": "propitiante clementia",
    "intit_divina_ordinante": "ordinante providentia", "intit_vir_inluster": "inluster", "intit_imperator_augustus": "imperator augustus",
    "intit_rex_francorum": "rex francorum", "intit_romanorum": "romanorum", "arenga_si": "arenga", "corrob_anulo": "anneau anulo",
    "corrob_bulla": "bulle", "corrob_sigillum": "sceau sigillo", "corrob_manu_propria": "manu propria",
    "corrob_nominis_karactere": "monogramme karactere", "signum_formula": "signum gloriosissimi", "recog_ad_vicem": "recognition vicem",
    "recog_recognovi": "recognition recognovi", "recog_subscripsi": "subscripsi", "archicapellanus": "archichapelain archicapellanus",
    "archicancellarius": "archichancelier archicancellarius", "cancellarius": "chancelier", "notarius": "notaire",
    "dat_incarnationis": "incarnation", "dat_indictione": "indiction", "dat_regni": "anno regni", "dat_imperii": "anno imperii",
    "dat_feliciter_amen": "feliciter amen", "dat_in_dei_nomine": "in dei nomine", "data_per_manum": "data per manum",
    "astantibus": "astantibus", "grands_officiers": "dapifer buticularius", "cancellaria_vacante": "vacante cancellaria",
    "sanction_anathema": "anathema", "sanction_pecuniaire": "libras auri", "immunitas": "immunité", "tuitio_mundeburdium": "mundeburdium",
    "palatium": "palatio", "intercessor": "interventu", "reine_nommee": "reine coniux",
    "attache:plaque": "sceau plaqué", "attache:lacs_de_soie": "lacs de soie", "attache:double_queue": "double queue",
    "attache:simple_queue": "simple queue", "cire:verte": "cire verte", "cire:jaune_ou_blanche": "cire jaune",
    "support:papyrus": "papyrus", "support:papier": "papier", "monogramme:present": "monogramme",
}
SOV_NAME = {}


def novelty_claim(c: dict) -> str:
    g = c.get("group", "")
    who = SOV_NAME.get(g, "") if g in SOV_NAME else ""
    def q(f):
        if f in QUERY_WORDS:
            return QUERY_WORDS[f]
        if f.startswith("notaire:"):
            return f"{f[8:]} notarius"
        if f.startswith("superieur:"):
            return f"vicem {f[10:]}"
        if f.startswith("recog:"):
            return "recognovit" if "3e" in f else "recognovi"
        if f.startswith("type:"):
            return {"diplome": "diplôme", "charte": "charte", "charte_m": "charte", "mandement": "mandement",
                    "patente": "lettres patentes", "ls": "lettre signée", "diplome_mono": "diplôme monogramme"}.get(f[5:], f[5:])
        if f.startswith("sceau:"):
            return {"disparu": "sceau perdu", "conserve": "sceau conservé", "fragment": "sceau fragment"}.get(f[6:], "sceau")
        if f.startswith("tradition:"):
            return {"pseudo_original": "pseudo-original", "faux_medieval": "faux", "vidimus": "vidimus",
                    "original_interpole": "interpolé"}.get(f[10:], "")
        return ""
    feats = [c.get("a"), c.get("b"), c.get("si"), c.get("alors"), c.get("trait")]
    words = " ".join(q(f) for f in feats if f)
    years = ""
    return f"{who} {words}{years}".strip()

ROMAN = {"m": 1000, "d": 500, "c": 100, "l": 50, "x": 10, "v": 5, "i": 1}
WORDNUM = {"millesimo": 1000, "nongentesimo": 900, "octingentesimo": 800, "septingentesimo": 700,
           "sexcentesimo": 600, "quingentesimo": 500, "quadringentesimo": 400, "trecentesimo": 300,
           "ducentesimo": 200, "centesimo": 100, "nonagesimo": 90, "octogesimo": 80, "septuagesimo": 70,
           "sexagesimo": 60, "quinquagesimo": 50, "quadragesimo": 40, "tricesimo": 30, "trigesimo": 30,
           "vicesimo": 20, "vigesimo": 20, "decimo": 10, "nono": 9, "octavo": 8, "septimo": 7, "sexto": 6,
           "quinto": 5, "quarto": 4, "tercio": 3, "tertio": 3, "secundo": 2, "primo": 1, "undecimo": 11,
           "duodecimo": 12}


def roman_value(s: str) -> int | None:
    s = re.sub(r"[^mdclxvi]", "", s.lower())
    if not s:
        return None
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


WORD_SPLIT = re.compile("|".join(sorted(WORDNUM, key=len, reverse=True)))
SKIP_BEFORE = {"domini", "dominice", "dominicae", "dominica", "christi", "verbi", "nostri", "iesu", "jesu", "ihesu",
               "ab", "anno", "et", "incarnationis", "incarnatione", "incarnacionis", "d", "n", "i", "j", "c"}


ROMAN_OK = re.compile(r"m{0,3}(?:cm|cd|d?c{0,4})(?:xc|xl|l?x{0,4})(?:ix|iv|v?i{0,5})")
FOLLOW_OK = {"et", "in", "ab", "a", "de", "die", "per", "sub", "mense", "anno", "data", "datum", "actum", "regni", "regnante",
             "indictione", "indict", "indictionis", "epacta", "concurrente", "imperii", "imperante", "nostri", "vero", "kal",
             "idus", "nonas", "feliciter", "amen"}


def numeral_run(text: str) -> int | None:
    """Somme d'une suite de nombres en tête de `text` : chiffres romains (« m° c° lxx° »), mots (« millesimo centesimo
    tricesimo septimo », « decimonono ») ou mélange (« millesimo xlii »). S'arrête au premier mot qui n'en est pas.
    S'ABSTIENT (None) devant une lecture douteuse : chiffre romain mal formé (« dcccclll »), chiffre arabe collé
    (« mccxx1x »), ou fragment court illisible juste après (« m[vji », « m° ce" »)."""
    v, seen, romans, last_end, last_word = 0, False, [], 0, False
    toks = list(re.finditer(r"[a-z]+", text))
    for n, mt in enumerate(toks):
        tok = mt.group(0)
        nxt = toks[n + 1].group(0) if n + 1 < len(toks) else ""
        if tok.endswith(("e", "um", "us")) and re.sub(r"(?:e|um|us)$", "o", tok) in WORDNUM:
            tok = re.sub(r"(?:e|um|us)$", "o", tok)      # OCR et variantes (« nonagesime », « millesimum »)
        if seen and last_word and v % 10:
            if tok == "decimo" and v % 100 < 10:
                v += 10                 # « septimo decimo » = 17
                last_end = mt.end()
            break                       # unités données : la suite est un quantième (« decimonono, tercio die »)
        if seen and nxt in ("die", "diei", "mensis"):
            break
        if re.fullmatch(r"[mdclxvi]+", tok) and (seen or len(tok) > 1 or tok == "m"):   # « D. N. I. C. » = Domini nostri…
            if seen and re.search(r"\d", text[last_end:mt.start()]):
                return None
            romans.append(tok)
            v += roman_value(tok) or 0
            seen, last_end, last_word = True, mt.end(), False
            continue
        parts = WORD_SPLIT.findall(tok)
        if parts and "".join(parts) == tok:
            v += sum(WORDNUM[w] for w in parts)
            seen, last_end, last_word = True, mt.end(), True
            continue
        if not seen and tok in SKIP_BEFORE:
            continue
        if seen and (re.search(r"\d", text[last_end:mt.start()]) or (len(tok) <= 3 and tok not in FOLLOW_OK)
                     or re.search(r"esim|esm|esin|ensim|simo$", tok)):   # mot-nombre abîmé (« ccntesimo »)
            return None
        break
    if not seen:
        return None
    if romans and not (all(ROMAN_OK.fullmatch(r) for r in romans) and ROMAN_OK.fullmatch("".join(romans))):
        return None
    return v


def year_and_source(dating: str, header: str) -> tuple[int | None, str | None]:
    """Année estimée d'un acte et sa source : `incarnation` (clause de date, chiffres romains ou en toutes lettres),
    `entete` (année de l'éditeur à côté d'un mois), `titre_courant` (« An. 840. » de Bouquet, moins sûr)."""
    f = re.sub(r"(\w)-\s+(\w)", r"\1\2", fold(dating or ""))     # coupures de fin de ligne (« quadra- gesimo »)
    for m in re.finditer(r"(?:incarna\w+|anno\s+domini\b)", f):
        v = numeral_run(f[m.end():m.end() + 90])
        if v and 500 <= v <= 1400:
            return v, "incarnation"
    months = (r"(?:janv|fevr|febr|mars|marz|avril|april|apr|mai|may|juin|juni|jun|juil|juli|jul|aout|aug|sept|"
              r"oct|okt|nov|dec|dez|kal|non|id)\w*")
    h = fold(header or "")
    m = re.search(rf"\b(5\d\d|6\d\d|7\d\d|8\d\d|9\d\d|1[0-3]\d\d)\b[\s,.()-]{{0,4}}(?:\d{{1,2}}(?:er|e)?\.?\s*)?{months}", h) or \
        re.search(rf"{months}[\s.]*(?:\d{{1,2}}[\s,]*)?(5\d\d|6\d\d|7\d\d|8\d\d|9\d\d|1[0-3]\d\d)\b", h)
    if m:
        return int(m.group(1)), "entete"
    # titre courant de Bouquet (Recueil des historiens des Gaules) : « An. 840. » ; la dernière occurrence est la plus proche
    ms = re.findall(r"\ban\.\s*(5\d\d|6\d\d|7\d\d|8\d\d|9\d\d|1[0-3]\d\d)\b", h)
    if ms:
        return int(ms[-1]), "titre_courant"
    return None, None


def year_of(dating: str, header: str) -> int | None:
    return year_and_source(dating, header)[0]


RECOG_NOTARY = re.compile(r"([A-Za-zÆæŒœ]{3,})\W*(?:(?:archi)?episcopus\W+|abbas\W+|presb[iy]ter\W+)?(?:\w{0,3}\W+)?(?:notarius|cancellarius|capellanus|cappellanus|subdiaconus|"
                          r"diaconus|ad\s*vicem|advicem|vice\b|recognov)", re.I)
RECOG_SUPERIOR = re.compile(r"(?:ad\s*vicem|advicem|vice)\s+(?:domini\s+|domni\s+|\W+)*([A-Za-z]{3,})", re.I)
NOT_NAMES = {"ego", "regis", "domni", "domini", "ad", "vicem", "notarius", "cancellarius", "data", "datum", "actum", "signum",
             "episcopus", "archiepiscopus", "abbas", "presbiter", "presbyter", "capellanus", "diaconus", "subdiaconus",
             "archicapellanus", "archicancellarius", "cancellarii", "imperatoris", "summi", "sacri", "palatii", "nostri",
             "recognovi", "recognovit", "subscripsi", "subscripsit", "relegi", "scripsi"}


def canon_name(name: str | None) -> str | None:
    """Forme canonique d'un nom latin pour le comptage : u/v/w et uu/vv confondus, h initial muet gardé
    (« Hludowici » = « Hludovici », « Uuilligisi » = « Willigisi »)."""
    if not name:
        return None
    return re.sub(r"[uvw]+", "v", name.lower()).replace("j", "i")


def recognition_people(recog: str) -> tuple[str | None, str | None]:
    """(notaire, supérieur) lus dans la recognition, formes canoniques (`canon_name`) ; None si illisible."""
    r = fold(recog or "")
    who = next((m.group(1).lower() for m in RECOG_NOTARY.finditer(r) if m.group(1).lower() not in NOT_NAMES), None)
    m2 = RECOG_SUPERIOR.search(r)
    sup = m2.group(1).lower() if m2 and m2.group(1).lower() not in NOT_NAMES else None
    return canon_name(who), canon_name(sup)


def issuer_of(con, pub_id: str, intit: str, text: str, pub_sov: dict) -> str:
    sovs = pub_sov.get(pub_id, [])
    if len(sovs) == 1:
        return sovs[0]
    from karolin.knowledge.scan import latin_names
    names = latin_names((intit or "") + " " + (text or "")[:300])
    names = [n for n in names if n != "regina"]
    if names:
        return f"{names[0]}@{pub_id}"
    return f"?@{pub_id}"


def fisher(a: int, b: int, c: int, d: int) -> float:
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, b], [c, d]])[1])


def bh(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, pvals[i] * n / rank)
        q[i] = prev
    return q


def acts_population(con) -> list[dict]:
    pub_sov = collections.defaultdict(list)
    for p, s in con.execute("SELECT publication_id, sovereign_id FROM publication_sovereign"):
        pub_sov[p].append(s)
    out = []
    for r in con.execute("SELECT id, publication_id, number, page_start, label_start, intitulatio, dating, recognition, "
                         "header, text, has_invocation, chars, seq FROM edition_act"):
        rid, pub, num, page, label, intit, dating, recog, header, text, inv, chars, seq = r
        blob = fold(" ".join(x for x in (intit, text, dating, recog) if x))
        blob = re.sub(r"\s+", " ", blob)
        feats = {k for k, rx in FEAT_RE.items() if rx.search(blob)}
        who, sup = recognition_people(recog)
        if who:
            feats.add(f"notaire:{who}")
        if sup:
            feats.add(f"superieur:{sup}")
        if recog and re.search(r"recognovit", fold(recog)):
            feats.add("recog:3e_personne")
        elif recog and re.search(r"recognovi\b", fold(recog)):
            feats.add("recog:1re_personne")
        year, ysrc = year_and_source(dating, header)
        out.append({"id": rid, "publication_id": pub, "number": num, "page": page, "label": label,
                    "issuer": issuer_of(con, pub, intit, text, pub_sov), "year": year, "year_src": ysrc,
                    "chars": chars, "seq": seq, "features": feats})
    resolve_issuers(con, out, pub_sov)
    return out


# Nom latin de la suscription → souverains possibles (prénom français de la table `sovereign`).
LATIN_TO_FRENCH = {
    "karolus": ("Charles", "Charlemagne"), "hludowicus": ("Louis",), "lotharius": ("Lothaire",), "pippinus": ("Pépin",),
    "karlomannus": ("Carloman",), "odo": ("Eudes",), "rodulfus": ("Raoul", "Rodolphe"), "robertus": ("Robert",),
    "hugo": ("Hugues",), "henricus": ("Henri",), "philippus": ("Philippe",), "iohannes": ("Jean",), "arnulfus": ("Arnulf",),
    "zuentiboldus": ("Zwentibold",), "conradus": ("Conrad",), "otto": ("Otton",), "boso": ("Boson",),
    "childericus": ("Childéric",), "childebertus": ("Childebert",), "dagobertus": ("Dagobert",), "chlotharius": ("Clotaire",),
    "chlodoveus": ("Clovis",), "theudericus": ("Thierry",), "chilpericus": ("Chilpéric",),
}
# Souverains hors de la table Karolin dont les actes figurent dans les éditions découpées (MGH, Diplomata regum et
# imperatorum Germaniae) : années de règne usuelles, pour départager les homonymes. Préfixe « ext: ».
EXTERNAL_RULERS = {
    "ext:otton1": ("Otton", 936, 973), "ext:otton3": ("Otton", 983, 1002), "ext:henri1-germ": ("Henri", 919, 936),
    "ext:henri2-germ": ("Henri", 1002, 1024), "ext:conrad2": ("Conrad", 1024, 1039),
}


def set_brackets(acts: list[dict]) -> None:
    """Acte sans année : fourchette donnée par les actes datés qui l'encadrent dans l'ordre de l'édition
    (les recueils sont chronologiques). Fourchette retenue seulement si elle est ordonnée et courte (≤ 15 ans)."""
    by_pub = collections.defaultdict(list)
    for a in acts:
        by_pub[a["publication_id"]].append(a)
    for rows in by_pub.values():
        rows.sort(key=lambda r: (r.get("seq") or 0))
        prev = None
        for r in rows:
            if r.get("year"):
                prev = r["year"]
            elif prev is not None:
                r["_prev"] = prev
        nxt = None
        for r in reversed(rows):
            if r.get("year"):
                nxt = r["year"]
            elif nxt is not None and r.get("_prev") is not None:
                lo, hi = r["_prev"], nxt
                if lo <= hi and hi - lo <= 15:
                    r["bracket"] = (lo, hi)
        for r in rows:
            r.pop("_prev", None)


def resolve_issuers(con, acts: list[dict], pub_sov: dict | None = None, tol: int = 2, neighbours: bool = True) -> dict:
    """Remplace un émetteur « nom latin@édition » par le souverain quand un seul convient : même prénom, règne
    (± `tol` ans) contenant l'année estimée, ou seul candidat parmi les souverains rattachés à l'édition.
    L'émetteur brut reste dans `issuer_brut` ; les candidats restants dans `issuer_candidats`."""
    if pub_sov is None:
        pub_sov = collections.defaultdict(list)
        for p, s in con.execute("SELECT publication_id, sovereign_id FROM publication_sovereign"):
            pub_sov[p].append(s)
    rulers = []
    seen = set()
    for sid, name, reign in con.execute("SELECT id, name, reign FROM sovereign"):
        ys = [int(y) for y in re.findall(r"\d{3,4}", reign or "")]
        key = (name, tuple(ys))
        if not ys or key in seen:
            continue
        seen.add(key)
        rulers.append((sid, name, min(ys), max(ys)))
    rulers += [(sid, n, a, b) for sid, (n, a, b) in EXTERNAL_RULERS.items()]
    stats = collections.Counter()
    if neighbours:
        set_brackets(acts)
    for a in acts:
        iss = a["issuer"]
        if "@" not in iss or iss.startswith("?"):
            stats["inchange"] += 1
            continue
        latin, pub = iss.split("@", 1)
        firsts = LATIN_TO_FRENCH.get(latin, ())
        cands = [r for r in rulers if any(r[1] == f or r[1].startswith(f + " ") for f in firsts)]
        y = a.get("year")
        pick = None
        how = "annee"
        if not y and a.get("bracket"):
            lo, hi = a["bracket"]
            fit = [r for r in cands if r[2] - tol <= hi and lo <= r[3] + tol]
            if len(fit) == 1:
                pick, how = fit[0][0], "voisinage"
            cands_left = fit
        elif y:
            fit = [r for r in cands if r[2] - tol <= y <= r[3] + tol]
            if len(fit) == 1:
                pick = fit[0][0]
            cands_left = fit
        else:
            cands_left = cands
        if pick is None:
            inpub = [r for r in cands_left if r[0] in pub_sov.get(pub, [])]
            if len(inpub) == 1:
                pick = inpub[0][0]
        a["issuer_brut"] = iss
        if pick:
            a["issuer"] = pick
            a["issuer_par"] = how
            stats["resolu_" + how] += 1
        else:
            a["issuer_candidats"] = [r[0] for r in cands_left][:8]
            stats["ambigu" if cands_left else "sans_candidat"] += 1
    return dict(stats)


def witnesses_population(con) -> list[dict]:
    out = []
    for r in con.execute("SELECT id, sovereign_id, year, tradition_class, support, material, seal_status, monogram, "
                         "act_type FROM witness"):
        wid, sov, year, trad, support, material, seal, mono, atype = r
        s = fold(" ".join(x for x in (support, material) if x))
        feats = set()
        if atype:
            feats.add(f"type:{atype}")
        if seal:
            feats.add(f"sceau:{seal}")
        if trad:
            feats.add(f"tradition:{trad}")
        if "plaque" in s:
            feats.add("attache:plaque")
        if "lacs" in s or "soie" in s:
            feats.add("attache:lacs_de_soie")
        if "double queue" in s:
            feats.add("attache:double_queue")
        if "simple queue" in s:
            feats.add("attache:simple_queue")
        if "cire verte" in s:
            feats.add("cire:verte")
        if "cire jaune" in s or "cire blanche" in s:
            feats.add("cire:jaune_ou_blanche")
        if "papyrus" in s:
            feats.add("support:papyrus")
        if "papier" in s:
            feats.add("support:papier")
        if mono or atype == "diplome_mono":
            feats.add("monogramme:present")
        out.append({"id": wid, "issuer": sov or "?", "year": year, "features": feats})
    return out


def family(feat: str) -> str:
    if ":" in feat:
        return feat.split(":")[0]
    for pre in ("inv_", "intit_", "recog_", "dat_", "corrob_", "sanction_"):
        if feat.startswith(pre):
            return pre
    return feat


def drop_year_outliers(pop: list[dict], reigns: dict) -> None:
    """Années estimées hors de toute vraisemblance : retirées (règne connu ± 5 ans, sinon médiane ± 80 ans)."""
    groups = collections.defaultdict(list)
    for r in pop:
        groups[r["issuer"]].append(r)
    for g, rows in groups.items():
        ys = sorted(r["year"] for r in rows if r.get("year"))
        if not ys:
            continue
        lo, hi = reigns.get(g, (None, None))
        if lo is None:
            med = ys[len(ys) // 2]
            lo, hi = med - 80, med + 80
        else:
            lo, hi = lo - 5, hi + 5
        for r in rows:
            if r.get("year") and not (lo <= r["year"] <= hi):
                r["year_rejete"] = r["year"]
                r["year"] = None


def label(feat: str) -> str:
    if feat in FORMULA_FEATURES:
        return FORMULA_FEATURES[feat][1]
    if feat.startswith("notaire:"):
        return f"le notaire « {feat[8:].capitalize()} » (recognition)"
    if feat.startswith("superieur:"):
        return f"« ad vicem {feat[10:].capitalize()} » (recognition)"
    if feat == "recog:3e_personne":
        return "« recognovit » (3e personne)"
    if feat == "recog:1re_personne":
        return "« recognovi » (1re personne)"
    return feat.replace(":", " : ").replace("_", " ")


def mine(pop: list[dict], name: str, min_group: int = 30, min_support: int = 15) -> list[dict]:
    groups = collections.defaultdict(list)
    for r in pop:
        groups[r["issuer"]].append(r)
    groups = {k: v for k, v in groups.items() if len(v) >= min_group and not k.startswith("?")}
    groups["*tous*"] = pop
    tests, cands = [], []
    for g, rows in groups.items():
        n = len(rows)
        cnt = collections.Counter(f for r in rows for f in r["features"])
        feats = [f for f, c in cnt.items() if min_support <= c <= n - 3]
        for a, b in itertools.combinations(sorted(feats), 2):
            if g == "*tous*" or family(a) == family(b):
                continue   # associations : à l'intérieur d'un émetteur seulement (pas de confusion d'époques)
            ab = sum(1 for r in rows if a in r["features"] and b in r["features"])
            na, nb = cnt[a], cnt[b]
            t = [ab, na - ab, nb - ab, n - na - nb + ab]
            if min(t) < 0:
                continue
            expected = na * nb / n
            lift = ab / expected if expected else 0.0
            tests.append({"population": name, "group": g, "n": n, "a": a, "b": b, "ab": ab, "na": na, "nb": nb,
                          "lift": lift, "p": fisher(*t)})
        # règles et exceptions
        for a in feats:
            ra = [r for r in rows if a in r["features"]]
            for b in feats:
                if a == b:
                    continue
                k = sum(1 for r in ra if b in r["features"])
                conf = k / len(ra)
                base = cnt[b] / n
                if len(ra) >= min_support and conf >= 0.9 and conf < 1.0 and base < 0.8:
                    exc = [r for r in ra if b not in r["features"]]
                    lens = sorted(r["chars"] for r in ra if r.get("chars"))
                    med = lens[len(lens) // 2] if lens else None
                    cands.append({"kind": "regle_et_exceptions", "population": name, "group": g, "n_groupe": n,
                                  "si": a, "alors": b, "cas": len(ra), "conformes": k, "confiance": round(conf, 3),
                                  "frequence_de_base": round(base, 3),
                                  "exceptions": [{**{k2: r.get(k2) for k2 in ("id", "publication_id", "number", "page", "label", "year", "chars")
                                                     if r.get(k2) is not None},
                                                  **({"texte_court": True} if med and r.get("chars") and r["chars"] < 0.5 * med else {})}
                                                 for r in exc[:12]],
                                  "exceptions_texte_court": sum(1 for r in exc if med and r.get("chars") and r["chars"] < 0.5 * med),
                                  "enonce": (f"{'Chez ' + g if g != '*tous*' else 'Dans toute la population'} ({name}), "
                                             f"{label(a)} s'accompagne de {label(b)} dans {k}/{len(ra)} cas "
                                             f"(fréquence de base {base:.0%}) ; {len(exc)} exception(s) nommée(s).")})
        # bornes chronologiques : début ou fin d'un usage AU COURS du règne, statistiquement établis
        if g != "*tous*":
            dated = [r for r in rows if r.get("year")]
            for f in feats:
                ys = sorted(r["year"] for r in dated if f in r["features"])
                if len(ys) < 5 or not dated:
                    continue
                freq = len(ys) / len(dated)
                before = [r for r in dated if r["year"] < ys[0]]
                after = [r for r in dated if r["year"] > ys[-1]]
                for side, others, edge in (("introduction", before, ys[0]), ("abandon", after, ys[-1])):
                    p_none = (1 - freq) ** len(others)
                    if len(others) >= 8 and p_none < 1e-3:
                        span = [min(r["year"] for r in others), max(r["year"] for r in others)]
                        cands.append({"kind": "bornes_chronologiques", "population": name, "group": g, "trait": f,
                                      "sens": side, "borne": edge, "premiere": ys[0], "derniere": ys[-1],
                                      "n_dates_avec_trait": len(ys), "actes_dates_sans_trait_hors_borne": len(others),
                                      "periode_hors_borne": span, "p_absence_par_hasard": p_none,
                                      "exemples_hors_borne": [{k2: r.get(k2) for k2 in ("id", "publication_id", "number", "page", "year")
                                                               if r.get(k2) is not None} for r in others[:8]],
                                      "enonce": (f"Chez {g} ({name}), {label(f)} "
                                                 + (f"n'apparaît qu'à partir de {edge}" if side == "introduction" else f"disparaît après {edge}")
                                                 + f" : aucun des {len(others)} actes datés de {span[0]}–{span[1]} ne le porte, alors qu'il "
                                                 f"figure dans {freq:.0%} des actes datés du groupe (p ≈ {p_none:.1e}).")})
    qs = bh([t["p"] for t in tests]) if tests else []
    for t, q in zip(tests, qs):
        t["q"] = q
        if q < 0.01 and (t["lift"] >= 2 or t["lift"] <= 0.5):
            sens = "fréquemment ensemble" if t["lift"] >= 2 else "rarement ensemble"
            cands.append({"kind": "association", **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in t.items()},
                          "enonce": (f"{'Chez ' + t['group'] if t['group'] != '*tous*' else 'Dans toute la population'} "
                                     f"({name}, {t['n']} actes), {label(t['a'])} et {label(t['b'])} sont {sens} : "
                                     f"{t['ab']} actes ont les deux pour {t['na'] * t['nb'] / t['n']:.1f} attendus "
                                     f"(rapport {t['lift']:.2f}, q = {q:.1e}).")})
    return cands


def run(novelty_top: int = 40) -> dict:
    con = sqlite3.connect(DB)
    t0 = time.time()
    acts = acts_population(con)
    wits = witnesses_population(con)
    reigns = {}
    for sid, reign in con.execute("SELECT id, reign FROM sovereign"):
        ys = [int(y) for y in re.findall(r"\d{3,4}", reign or "")]
        if ys:
            reigns[sid] = (min(ys), max(ys))
    drop_year_outliers(acts, reigns)
    cands = mine(acts, "actes des éditions") + mine(wits, "témoins Karolin")
    # rang : les exceptions de règles fortes et les associations les plus marquées d'abord
    def score(c):
        if c["kind"] == "regle_et_exceptions":
            return 3 + c["confiance"] + min(c["cas"], 200) / 200
        if c["kind"] == "association":
            return 2 + min(abs(math.log(max(c["lift"], 1e-3))), 3) / 3 - math.log10(max(c["q"], 1e-300)) / 300
        return 1 + min(-math.log10(max(c.get("p_absence_par_hasard", 1.0), 1e-300)), 30) / 30
    cands.sort(key=score, reverse=True)
    for i, c in enumerate(cands):
        c["id"] = f"cand:{i:05d}"
    SOV_NAME.update({sid: name for sid, name in con.execute("SELECT id, name FROM sovereign")})
    for sid, name in list(SOV_NAME.items()):
        from karolin.knowledge.entities import SOVEREIGN_FORMS
        if SOVEREIGN_FORMS.get(sid):
            SOV_NAME[sid] = SOVEREIGN_FORMS[sid][0]
    if novelty_top:
        from karolin.knowledge.novelty import prior_statements
        for c in cands[:novelty_top]:
            claim = novelty_claim(c)
            c["requete_nouveaute"] = claim
            r = prior_statements(claim, k=3, semantic=False)
            g = c.get("group", "")
            who = SOV_NAME.get(g, "")
            if who and claim.startswith(who) and r["verdict"] != "deja_formule_probable":
                general = prior_statements(claim[len(who):].strip(), k=3, semantic=False)
                if general["verdict"] == "deja_formule_probable":
                    r = dict(general, verdict="regle_generale_connue")
            c["nouveaute"] = {"verdict": r["verdict"], "couverture": r["meilleure_couverture"],
                              "passages": [{k: p.get(k) for k in ("publication_id", "page", "page_imprimee", "authors",
                                                                  "year", "title", "coverage")} for p in r["passages"]]}
    res = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
           "populations": {"actes des éditions": len(acts), "témoins Karolin": len(wits),
                           "actes datés": sum(1 for a in acts if a["year"]),
                           "émetteurs identifiés": len({a["issuer"] for a in acts if not a["issuer"].startswith("?")})},
           "traits": {k: v[1] for k, v in FORMULA_FEATURES.items()},
           "comptes": dict(collections.Counter(c["kind"] for c in cands)),
           "avertissement": ("candidats mesurés, pas des conclusions : traits repérés par expressions régulières dans un "
                             "texte d'OCR (rappel imparfait), émetteur et année estimés ; chaque candidat doit être relu "
                             "sur les actes nommés et confronté aux explications ordinaires avant d'être retenu"),
           "candidats": cands}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    con.execute("DROP TABLE IF EXISTS pattern_candidate")
    con.execute("CREATE TABLE pattern_candidate (id TEXT PRIMARY KEY, kind TEXT, population TEXT, grp TEXT, enonce TEXT, json TEXT)")
    con.executemany("INSERT INTO pattern_candidate VALUES (?,?,?,?,?,?)",
                    [(c["id"], c["kind"], c["population"], c["group"], c["enonce"], json.dumps(c, ensure_ascii=False)) for c in cands])
    con.commit()
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--novelty", type=int, default=100000)
    a = ap.parse_args(argv)
    r = run(a.novelty)
    print(json.dumps({k: r[k] for k in ("seconds", "populations", "comptes")}, ensure_ascii=False, indent=1))
    for c in r["candidats"][:15]:
        print("-", c["id"], c["kind"], "|", c["enonce"][:260], "|", (c.get("nouveaute") or {}).get("verdict"))


if __name__ == "__main__":
    main()
