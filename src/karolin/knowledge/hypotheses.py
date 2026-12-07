"""Mise à l'épreuve, sur la mémoire exacte, d'une hypothèse formulée par l'étude (modèle + Claude).

L'étude doit produire des hypothèses NOUVELLES ; ce module sert à ce qu'aucune ne soit avancée sans
avoir été confrontée aux actes. Il ne formule rien lui-même : il compte, teste et nomme.

Populations :
- `actes` : les actes des éditions (`edition_act`, texte latin d'OCR), avec émetteur et année estimés
  (voir `karolin.knowledge.patterns`) ;
- `temoins` : les témoins de la base Karolin (`witness`), traits du sceau, de l'attache, du support ;
- `sceaux` : les types de sceaux du catalogue Douët d'Arcq (`seal_type`, 96), traits de la légende (`leg_*` :
  ordre GRATIA DEI / DEI GRATIA, place de REX, SIGILLUM au génitif, croix initiale, séparateurs…) et de
  l'image (`img_*` : trône, lions, sceptre, fleur de lis, couronne, buste, profil, intaille, écu…).

Un trait s'écrit :
- un nom de `patterns.FORMULA_FEATURES` (ex. `corrob_anulo`), un trait dérivé (`notaire:hildibaldvs`,
  `superieur:villigisi` — noms ramenés à `patterns.canon_name`, u/v/w confondus —, `recog:3e_personne`) ou un trait des témoins (`sceau:plaque`, `attache:double_queue`,
  `type:diplome_mono`) ;
- `re:<expression régulière>` cherchée dans le texte normalisé (minuscules, sans diacritiques) — pour
  tester une formule que la liste ne prévoit pas ;
- une conjonction `a & b & !c`, ou une disjonction `a | b` (pas de mélange des deux).

Sorties : table 2×2, test exact de Fisher, rapport des fréquences, intervalles de Wilson, exceptions
nommées (acte, édition, page, année, extrait court), répartition par émetteur et par quart de siècle,
premières et dernières attestations datées, contrôle de nouveauté de l'énoncé, et les LIMITES qui
s'appliquent (rappel des expressions régulières sur l'OCR, années estimées, couverture des éditions).
"""
from __future__ import annotations

import collections
import math
import re
import sqlite3
import unicodedata
from pathlib import Path

from karolin.knowledge import patterns as P
from karolin.knowledge.entities import fold

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
MAX_REGEX = 200
EXCERPT = 240
_cache: dict = {}


# ----------------------------------------------------------------------------- populations
def _reigns(con) -> dict:
    out = {}
    for sid, reign in con.execute("SELECT id, reign FROM sovereign"):
        ys = [int(y) for y in re.findall(r"\d{3,4}", reign or "")]
        if ys:
            out[sid] = (min(ys), max(ys))
    return out


# Traits des sceaux (catalogue Douët d'Arcq, table `seal_type`) : légende (texte replié, abréviations
# résolues par la forme : « DĪ GRĀ » → « di gra ») et description de l'image.
SEAL_FEATURES: dict[str, tuple[str, str, str]] = {   # nom : (champ, expression, libellé)
    "leg_absente": ("legende", r"^$|sans legende", "sans légende"),
    "leg_croix_initiale": ("brut", r"^\s*[†✱+✠✚☩*]", "légende ouverte par une croix ou une étoile"),
    "leg_gratia_dei": ("legende", r"\bgra(?:t|c)?i?a\.? d(?:e)?i\b|\bgra\.? di\b", "ordre « GRATIA DEI »"),
    "leg_dei_gratia": ("legende", r"\bd(?:e)?i\.? gr(?:a|ā)(?:t|c)?i?a?\b", "ordre « DEI GRATIA »"),
    "leg_xpe": ("legende", r"\bxpe\b", "invocation au Christ (« XPE PROTEGE / CONSERVA / ADIUVA »)"),
    "leg_misericordia_dei": ("legende", r"misericordia d(?:e)?i\b", "« MISERICORDIA DEI »"),
    "leg_francorum": ("legende", r"\bfrancor|\bfrancie\b|\bfranco\b|\bfraco", "« FRANCORUM / FRANCIE »"),
    "leg_rex_avant_francorum": ("legende", r"\brex\b.{0,4}\bfra", "« REX FRANCORUM » (titre avant le peuple)"),
    "leg_francorum_avant_rex": ("legende", r"\bfranc\w*\b.{0,30}\brex\b", "« FRANCORUM … REX » (peuple avant le titre)"),
    "leg_imperator": ("legende", r"\bimp(?:erator)?\b|\bmp\b|\bags\b|\baug(?:ustus)?\b|\bimperatore\b", "titre impérial"),
    "leg_navarre": ("legende", r"navar", "« ET NAVARRE »"),
    "leg_sigillum": ("legende", r"^\W*(?:s|sig|sigillum|sigillu)\b", "légende au génitif ouverte par SIGILLUM / S'"),
    "leg_deux_points": ("brut", r"\S\s*:\s*\S", "mots séparés par deux points"),
    "leg_abreviations": ("brut", r"[ĪĀŪŌĒ]|[A-Z]\u0304|\d9\b|\b\w+9\b", "abréviations marquées (tildes, 9 = -us)"),
    "leg_regina": ("legende", r"\bregin", "« REGINA »"),
    "img_trone": ("description", r"\btrone|\bfaldistoire|\bsiege\b|\bassis", "roi assis / trône"),
    "img_lions": ("description", r"\blion", "trône ou ornement à têtes de lions"),
    "img_sceptre": ("description", r"\bsceptre", "sceptre"),
    "img_fleur_de_lis": ("description", r"fleur(?:s)? de ly|fleurdelis|fleurdelys|semé de fleurs", "fleur de lis"),
    "img_globe": ("description", r"\bglobe", "globe"),
    "img_couronne": ("description", r"\bcouronn", "couronne"),
    "img_laure": ("description", r"\blaur", "tête laurée"),
    "img_buste": ("description", r"\bbuste|mi-corps|a mi corps", "buste / mi-corps"),
    "img_profil": ("description", r"\bprofil", "de profil"),
    "img_debout": ("description", r"\bdebout", "personnage debout"),
    "img_main_de_justice": ("description", r"main de justice", "main de justice"),
    "img_pierre_antique": ("description", r"\bintaille|pierre gravee|\bantique|\bcamee", "pierre gravée / intaille antique"),
    "img_ecu": ("description", r"\becu\b|\becusson|\barmes\b|\bblason", "écu / armoiries"),
    "img_barbe": ("description", r"\bbarb", "barbe"),
}
SEAL_RE = {k: (v[0], re.compile(v[1])) for k, v in SEAL_FEATURES.items()}


def seals_population(con) -> list[dict]:
    out = []
    for sid, num, sov, person, typ, years, desc, legend, note in con.execute(
            "SELECT id, num, sovereign_id, person, type, years, description, legend, note FROM seal_type"):
        raw = (legend or "").strip()
        leg = fold(raw.replace("(Sans légende.)", "")).strip()
        leg = re.sub(r"\s+", " ", re.sub(r"[·:•⁝,;]|(?<=\w)\.(?=\s|$)", " ", leg)).strip()   # séparateurs → espace
        fields = {"legende": leg, "brut": raw.replace("(Sans légende.)", ""), "description": fold(desc or "")}
        feats = {k for k, (field, rx) in SEAL_RE.items() if rx.search(fields[field])}
        t = fold(typ or "")
        kind = ("bulle" if "bulle" in t else "majeste" if "majeste" in t else "secret" if "secret" in t or "signet" in t
                else "reine" if "reine" in t else "absence_du_grand" if "absence" in t else "regence" if "regence" in t
                else "pierre_gravee" if "pierre" in t or "anneau" in t else "autre")
        feats.add(f"type:{kind}")
        if "reine" in fold(person or "") or kind == "reine":
            feats.add("personne:reine")
        ys = [int(y) for y in re.findall(r"\d{3,4}", years or "")]
        out.append({"id": sid, "issuer": sov or "?", "year": min(ys) if ys else None, "num": num, "person": person,
                    "type": typ, "features": feats,
                    "text": re.sub(r"\s+", " ", f"{leg} | {fold(desc or '')} | {fold(note or '')}")})
    return out


def populations(db: Path = DB) -> dict:
    key = str(db)
    if key in _cache:
        return _cache[key]
    con = sqlite3.connect(db)
    acts = P.acts_population(con)
    P.drop_year_outliers(acts, _reigns(con))
    texts = {}
    for rid, intit, text, dating, recog in con.execute("SELECT id, intitulatio, text, dating, recognition FROM edition_act"):
        texts[rid] = re.sub(r"\s+", " ", fold(" ".join(x for x in (intit, text, dating, recog) if x)))
    for a in acts:
        a["text"] = texts.get(a["id"], "")
    titles = {pid: (title, authors, year) for pid, title, authors, year in
              con.execute("SELECT id, title, authors, year FROM publication")}
    wits = P.witnesses_population(con)
    wtext = {}
    for wid, analysis, support, material, notes in con.execute(
            "SELECT w.id, COALESCE(w.analysis, l.analysis), w.support, w.material, w.notes "
            "FROM witness w LEFT JOIN legal_act l ON l.id = w.legal_act_id"):
        wtext[wid] = re.sub(r"\s+", " ", fold(" ".join(x for x in (analysis, support, material, notes) if x)))
    for w in wits:
        w["text"] = wtext.get(w["id"], "")
    seals = seals_population(con)
    names = {sid: name for sid, name in con.execute("SELECT id, name FROM sovereign")}
    names.update({sid: f"{n} ({a}–{b}, hors table Karolin)" for sid, (n, a, b) in P.EXTERNAL_RULERS.items()})
    con.close()
    _cache[key] = {"actes": acts, "temoins": wits, "sceaux": seals, "titles": titles, "names": names}
    return _cache[key]


# ----------------------------------------------------------------------------- traits
def label(name: str) -> str:
    return SEAL_FEATURES[name][2] if name in SEAL_FEATURES else P.label(name)


class TraitError(ValueError):
    pass


def _atom(term: str):
    term = term.strip()
    neg = term.startswith("!")
    if neg:
        term = term[1:].strip()
    if not term:
        raise TraitError("trait vide")
    if term.startswith("re:"):
        pat = term[3:]
        if len(pat) > MAX_REGEX:
            raise TraitError(f"expression régulière trop longue (> {MAX_REGEX} caractères)")
        if re.search(r"\([^)]*[+*][^)]*\)[+*{]", pat):
            raise TraitError("quantificateurs imbriqués refusés (risque de retour arrière exponentiel)")
        try:
            # diacritiques retirés comme dans le texte normalisé ; casse ignorée (les échappements ASCII restent intacts)
            rx = re.compile("".join(c for c in unicodedata.normalize("NFKD", pat) if not unicodedata.combining(c)), re.I)
        except re.error as e:
            raise TraitError(f"expression régulière invalide : {e}") from e

        def f(r, rx=rx):
            return rx.search(r.get("text") or "") is not None

        def where(r, rx=rx):
            m = rx.search(r.get("text") or "")
            return (m.start(), m.end()) if m else None
        desc = f"texte ~ /{pat}/"
    else:
        name = term
        if ":" in name and name.split(":", 1)[0] in ("notaire", "superieur"):
            name = name.split(":", 1)[0] + ":" + P.canon_name(name.split(":", 1)[1])

        def f(r, name=name):
            return name in r["features"]

        def where(r, name=name):
            rx = P.FEAT_RE.get(name) or (SEAL_RE[name][1] if name in SEAL_RE and SEAL_RE[name][0] != "brut" else None)
            if rx is not None:
                m = rx.search(r.get("text") or "")
                return (m.start(), m.end()) if m else None
            return None
        desc = label(name)
    if neg:
        return (lambda r, f=f: not f(r)), (lambda r: None), f"non ({desc})"
    return f, where, desc


def compile_trait(expr: str):
    """→ (prédicat, localisateur, description). `a & b & !c` ou `a | b`."""
    if not expr or not expr.strip():
        raise TraitError("trait vide")
    if "&" in expr and "|" in expr:
        raise TraitError("mélange de & et | non pris en charge : décomposer l'hypothèse")
    op = "&" if "&" in expr else "|"
    atoms = [_atom(t) for t in expr.split(op)]
    if len(atoms) == 1:
        return atoms[0]
    if op == "&":
        pred = lambda r: all(a[0](r) for a in atoms)
    else:
        pred = lambda r: any(a[0](r) for a in atoms)

    def where(r):
        for a in atoms:
            w = a[1](r)
            if w:
                return w
        return None
    return pred, where, (" et " if op == "&" else " ou ").join(a[2] for a in atoms)


def known_traits(population: str = "actes") -> dict:
    pops = populations()
    cnt = collections.Counter(f for r in pops[population] for f in r["features"])
    return {"population": population, "n": len(pops[population]),
            "traits": [{"trait": f, "libelle": label(f), "enregistrements": c} for f, c in cnt.most_common()],
            "syntaxe": "nom de trait, `re:<regex>` sur le texte normalisé, `a & b & !c`, `a | b`"}


# ----------------------------------------------------------------------------- statistiques
def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _ref(r: dict, pops: dict, population: str, where=None) -> dict:
    if population == "temoins":
        out = {"temoin": r["id"], "emetteur": r["issuer"], "annee": r.get("year")}
    elif population == "sceaux":
        out = {"sceau": r["id"], "douet_darcq_n": r.get("num"), "personne": r.get("person"), "type": r.get("type"),
               "emetteur": r["issuer"], "annee": r.get("year")}
    else:
        t = pops["titles"].get(r.get("publication_id"), (None, None, None))
        out = {"acte": r["id"], "edition": r.get("publication_id"), "titre_edition": t[0], "numero": r.get("number"),
               "page": r.get("page"), "page_imprimee": r.get("label"), "emetteur": r["issuer"], "annee": r.get("year"),
               "source_annee": r.get("year_src")}
        if r.get("issuer_brut"):
            out["emetteur_lu"] = r["issuer_brut"]
            out["emetteur_resolu_par"] = r.get("issuer_par")
    if where is not None:
        txt = r.get("text") or ""
        span = where(r)
        if span:
            a = max(0, span[0] - EXCERPT // 2)
            out["extrait_normalise"] = txt[a:a + EXCERPT]
    return out


def _issuer_match(r: dict, issuer: str) -> bool:
    return r["issuer"] == issuer or r["issuer"].split("@")[0] == issuer


def _strip_unsure(rows: list[dict]) -> list[dict]:
    """Copie sans les années tirées du titre courant (« An. 840. »), dont la justesse n'est pas mesurée."""
    out = []
    for r in rows:
        if r.get("year_src") == "titre_courant":
            r = dict(r, year=None, year_ecartee=r["year"])
        out.append(r)
    return out


def _filter(rows: list[dict], issuer: str, year_min, year_max, edition: str = "") -> list[dict]:
    out = rows
    if issuer:
        out = [r for r in out if _issuer_match(r, issuer)]
    if edition:
        out = [r for r in out if r.get("publication_id") == edition]
    if year_min is not None or year_max is not None:
        out = [r for r in out if r.get("year") and (year_min is None or r["year"] >= year_min)
               and (year_max is None or r["year"] <= year_max)]
    return out


def _profile(rows: list[dict], pred) -> dict:
    by_issuer = collections.defaultdict(lambda: [0, 0])
    by_q = collections.defaultdict(lambda: [0, 0])
    first_last: dict = {}
    for r in rows:
        hit = pred(r)
        by_issuer[r["issuer"]][0] += 1
        by_issuer[r["issuer"]][1] += hit
        if r.get("year"):
            q = r["year"] // 25 * 25
            by_q[q][0] += 1
            by_q[q][1] += hit
            if hit:
                fl = first_last.setdefault(r["issuer"], [r, r])
                if r["year"] < fl[0]["year"]:
                    fl[0] = r
                if r["year"] > fl[1]["year"]:
                    fl[1] = r
    return {"by_issuer": by_issuer, "by_q": by_q, "first_last": first_last}


def test_hypothesis(si: str, alors: str = "", population: str = "actes", emetteur: str = "",
                    annee_min: int | None = None, annee_max: int | None = None, comparer_emetteur: str = "",
                    coupure_annee: int | None = None, enonce: str = "", max_exceptions: int = 30,
                    edition: str = "", annees_sures: bool = True, db: Path = DB) -> dict:
    """Confronte une hypothèse aux actes. Voir la docstring du module pour la syntaxe des traits.

    - `si` seul : fréquence du trait, répartition par émetteur et par quart de siècle, bornes datées ;
    - `si` + `alors` : le trait A s'accompagne-t-il du trait B ? table 2×2, Fisher, exceptions nommées ;
    - `comparer_emetteur` : fréquence de `si` chez `emetteur` contre chez cet autre émetteur ;
    - `coupure_annee` : fréquence de `si` avant contre à partir de cette année ;
    - `enonce` : l'hypothèse en une phrase, contrôlée contre la littérature lue (nouveauté) ;
    - `edition` : restreindre à une édition (identifiant de publication) ;
    - `annees_sures` (par défaut) : n'utiliser que les années lues dans la clause de date ou données par l'éditeur
      à côté d'un mois, pas celles du titre courant.
    """
    if population not in ("actes", "temoins", "sceaux"):
        return {"erreur": "population : « actes », « temoins » ou « sceaux »"}
    try:
        pa, wa, da = compile_trait(si)
        pb, wb, db_ = compile_trait(alors) if alors else (None, None, None)
    except TraitError as e:
        return {"erreur": str(e), "aide": "known_traits(population) liste les traits disponibles"}
    pops = populations(db)
    rows_all = pops[population]
    if population == "actes" and annees_sures:
        rows_all = _strip_unsure(rows_all)
    rows = _filter(rows_all, emetteur, annee_min, annee_max, edition)
    max_exceptions = max(0, min(int(max_exceptions), 200))
    out: dict = {"hypothese": {"si": si, "si_libelle": da, "alors": alors or None, "alors_libelle": db_,
                               "population": population, "emetteur": emetteur or None, "edition": edition or None,
                               "annees": [annee_min, annee_max] if (annee_min or annee_max) else None},
                 "n_population_filtree": len(rows)}
    if not rows:
        out["resultat"] = "aucun enregistrement dans la population filtrée"
        out["limites"] = limits(population, rows_all, emetteur)
        return out
    na = sum(1 for r in rows if pa(r))
    out["si_frequence"] = {"k": na, "n": len(rows), "f": round(na / len(rows), 4), "ic95": wilson(na, len(rows))}

    if pb is not None:
        a_b = [r for r in rows if pa(r) and pb(r)]
        a_nb = [r for r in rows if pa(r) and not pb(r)]
        na_b = [r for r in rows if not pa(r) and pb(r)]
        n_rest = len(rows) - len(a_b) - len(a_nb) - len(na_b)
        t = [len(a_b), len(a_nb), len(na_b), n_rest]
        p = P.fisher(*t)
        conf = len(a_b) / na if na else None
        nb_given_not_a = len(na_b) / (len(na_b) + n_rest) if (len(na_b) + n_rest) else None
        base = (len(a_b) + len(na_b)) / len(rows)
        lift = (conf / base) if (conf is not None and base) else None
        out["table_2x2"] = {"A_et_B": t[0], "A_sans_B": t[1], "B_sans_A": t[2], "ni_A_ni_B": t[3]}
        out["test"] = {"fisher_p_bilateral": p, "P(B|A)": None if conf is None else round(conf, 4),
                       "P(B|A)_ic95": wilson(t[0], na), "P(B|non A)": None if nb_given_not_a is None else round(nb_given_not_a, 4),
                       "P(B)": round(base, 4), "rapport_P(B|A)/P(B)": None if lift is None else round(lift, 3)}
        out["exceptions_A_sans_B"] = {"n": len(a_nb),
                                      "liste": [_ref(r, pops, population, wa) for r in
                                                sorted(a_nb, key=lambda r: (r.get("year") or 9999))[:max_exceptions]]}
        out["exemples_A_et_B"] = [_ref(r, pops, population, wb) for r in a_b[:5]]
        out["lecture"] = describe_test(t, p, conf, base, na)
    else:
        prof = _profile(rows, pa)
        out["par_emetteur"] = sorted(
            [{"emetteur": g, "nom": pops["names"].get(g.split("@")[0]), "n": v[0], "k": v[1],
              "f": round(v[1] / v[0], 4), "ic95": wilson(v[1], v[0])} for g, v in prof["by_issuer"].items() if v[1]],
            key=lambda x: -x["k"])[:60]
        out["par_quart_de_siecle"] = [{"debut": q, "n": v[0], "k": v[1], "f": round(v[1] / v[0], 4)}
                                     for q, v in sorted(prof["by_q"].items())]
        out["bornes_datees"] = [{"emetteur": g, "premiere": _ref(fl[0], pops, population, wa),
                                 "derniere": _ref(fl[1], pops, population, wa)}
                                for g, fl in sorted(prof["first_last"].items(), key=lambda x: x[1][0]["year"])][:60]
        out["exemples"] = [_ref(r, pops, population, wa) for r in rows if pa(r)][:max(5, max_exceptions // 3)]

    if comparer_emetteur:
        other = _filter(rows_all, comparer_emetteur, annee_min, annee_max, edition)
        out["comparaison_emetteurs"] = compare_groups(rows, other, pa, emetteur or "population filtrée", comparer_emetteur)
    if coupure_annee is not None:
        dated = [r for r in rows if r.get("year")]
        before = [r for r in dated if r["year"] < coupure_annee]
        after = [r for r in dated if r["year"] >= coupure_annee]
        out["comparaison_coupure"] = compare_groups(before, after, pa, f"avant {coupure_annee}", f"à partir de {coupure_annee}")
    if enonce:
        try:
            from karolin.knowledge.novelty import prior_statements
            r = prior_statements(enonce, k=5)
            out["nouveaute"] = {k: r.get(k) for k in ("verdict", "meilleure_couverture", "passages", "voisins_semantiques",
                                                       "qualification") if k in r}
        except Exception as e:   # la mise à l'épreuve reste valable sans le contrôle de nouveauté
            out["nouveaute"] = {"erreur": f"{type(e).__name__}: {e}"}
    out["limites"] = limits(population, rows_all, emetteur)
    return out


def compare_groups(g1: list[dict], g2: list[dict], pred, n1: str, n2: str) -> dict:
    k1 = sum(1 for r in g1 if pred(r))
    k2 = sum(1 for r in g2 if pred(r))
    if not g1 or not g2:
        return {"erreur": "un des deux groupes est vide", n1: len(g1), n2: len(g2)}
    p = P.fisher(k1, len(g1) - k1, k2, len(g2) - k2)
    return {"groupes": [{"nom": n1, "k": k1, "n": len(g1), "f": round(k1 / len(g1), 4), "ic95": wilson(k1, len(g1))},
                        {"nom": n2, "k": k2, "n": len(g2), "f": round(k2 / len(g2), 4), "ic95": wilson(k2, len(g2))}],
            "fisher_p_bilateral": p,
            "lecture": (f"différence nette entre les deux groupes (p = {p:.1e})" if p < 0.01 else
                        f"différence non établie (p = {p:.2f}) ; avec ces effectifs, seule une différence d'environ "
                        f"{min_detectable(len(g1), len(g2)):.0%} ou plus aurait été détectée")}


def min_detectable(n1: int, n2: int) -> float:
    """Écart de fréquences détectable à 80 % de puissance (approximation normale, p = 0,5, α = 0,05)."""
    return (1.96 + 0.84) * math.sqrt(0.25 / max(n1, 1) + 0.25 / max(n2, 1))


def describe_test(t: list[int], p: float, conf, base: float, na: int) -> str:
    if na == 0:
        return "le trait A n'est attesté dans aucun enregistrement de la population filtrée : rien à tester"
    s = f"A est attesté {na} fois ; B l'accompagne dans {t[0]}/{na} cas ({conf:.0%}) contre {base:.0%} dans l'ensemble"
    if p < 0.01:
        s += f" : lien statistiquement net (Fisher p = {p:.1e})"
    else:
        s += f" : lien non établi (Fisher p = {p:.2f})"
    if t[1]:
        s += f" ; {t[1]} exception(s) nommée(s) à relire (autre main, faux, tradition, lacune de l'OCR…)"
    return s + "."


def limits(population: str, rows_all: list[dict], issuer: str) -> list[str]:
    out = []
    if population == "actes":
        pubs = collections.Counter(r["publication_id"] for r in rows_all if not issuer or _issuer_match(r, issuer))
        dated = sum(1 for r in rows_all if r.get("year"))
        unresolved = sum(1 for r in rows_all if "@" in r["issuer"] and not r["issuer"].startswith("?"))
        unnamed = sum(1 for r in rows_all if r["issuer"].startswith("?"))
        out += ["traits repérés par expressions régulières dans un texte d'OCR : rappel imparfait (une absence "
                "peut être une lacune de l'OCR ou une variante graphique) ; relire les exceptions",
                f"années : {dated}/{len(rows_all)} actes datés ; clause de date lue avec abstention devant un chiffre "
                "douteux (19 justes sur 19 sur un tirage de 40 tenu à l'écart, IC 95 % 0,83–1 ; abstention sur la moitié ; "
                "evaluation/knowledge/act_years_eval.json), sinon "
                "année de l'éditeur à côté d'un mois ; années du titre courant écartées sauf annees_sures=False",
                "population = actes des éditions effectivement découpées (pas tous les actes du souverain) : "
                + ", ".join(f"{p} ({n})" for p, n in pubs.most_common(8)),
                "émetteur = souverain de l'édition ; sinon nom latin de la suscription départagé par l'année (ou par les "
                "actes datés voisins dans l'édition : 271 accords sur 273) ; "
                f"{unresolved} actes restent « nom latin@édition » (homonymes non départagés), {unnamed} sans nom lisible",
                "actes carolingiens surtout datés par années de règne (non converties) : peu d'années sûres avant 900 ; "
                "annees_sures=False ajoute les années du titre courant de Bouquet (« An. 840. »), non mesurées"]
    elif population == "sceaux":
        out += [f"types de sceaux du catalogue Douët d'Arcq (1863) présents dans la base : {len(rows_all)} types, pas "
                "tous les sceaux royaux (lacune : Dalas 1991, Nielen 2011) ; effectifs faibles, tests peu puissants",
                "traits lus par expressions régulières dans la légende transcrite et la description de l'éditeur ; "
                "année = première année donnée pour le type (empreinte datée), pas la date de gravure de la matrice",
                "émetteur = souverain de rattachement dans Karolin (une reine est rattachée au règne : trait personne:reine)"]
    else:
        out += ["témoins de la base Karolin (catalogue de diplômes conservés avec images), pas tous les actes",
                "traits tirés des notices (support, matière, état du sceau) : une absence de mention n'est pas une absence"]
    out.append("une régularité mesurée n'est pas une explication : chercher les explications ordinaires "
               "(conservation, édition, catalogage, faux) avant d'en tirer une hypothèse historique")
    return out
