"""Alignement des actes extraits des éditions sur les actes Karolin (témoins, sceaux, images).

La cote AN imprimée en tête d'un acte est la preuve la plus forte (lien « fort », `extract.py`).
Elle est rare : beaucoup de témoins sont hors des AN ou cités dans un autre fonds, et l'OCR la
déforme. Ce module propose un second rattachement, **sur métadonnées**, publié avec ses indices et
marqué « probable » :

1. **Souverain compatible** : le nom de l'intitulation (« Karolus », « Hludowicus »…) doit pouvoir
   désigner le souverain Karolin de l'acte (table de formes latines par prénom).
2. **Même année** : année lue dans l'en-tête de l'éditeur (« 1190, du 25 mars… », « An. 884 ») ou
   dans la date de l'acte (« anno incarnationis DCCCCLXXX »). Un écart d'un an est admis, avec une
   pénalité, pour les styles de datation.
3. **Recoupements** :
   - même jour et même mois dans l'en-tête (en-têtes des recueils en français) ;
   - noms propres et mots distinctifs communs entre l'analyse Karolin et l'en-tête ou le début du
     texte, comparés sur leurs cinq premières lettres sans accents.

Un lien est proposé si le score atteint 2 et si le meilleur candidat devance le second d'au moins 1.
Sinon l'acte reste sans lien. Rien n'est forcé. Ce n'est pas une identification certaine : la
vérification se fait par lecture, et un échantillon est évalué dans `evaluation/acts/`.

Sortie : `research/acts/act_witness_links.jsonl` (identifiants, score, indices) et un résumé.
Usage : python -m karolin.acts.align [--acts data/acts/acts.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

from karolin.acts.extract import roman_to_int

ROOT = Path(__file__).resolve().parents[3]

# prénom français (premier mot du nom Karolin) → formes latines de l'intitulation
LATIN = {
    "charles": r"karol|carol|karl|karul",
    "louis": r"hludow|ludow|ludov|hlodow|lodov|lupovic|hludovic|ludewic|chlodow|hlodov",
    "lothaire": r"lothar|hlothar|hlotar|lotar|chlothar",
    "pepin": r"pippin|pipin|pepin",
    "carloman": r"carloman|karloman|karlman|carlman",
    "clovis": r"chlodov|clodov|chlodou|hlodov|chlodoveus",
    "childebert": r"childeber|hildeber",
    "clotaire": r"chlothar|clothar|chlotachar|hlothar|chlotar",
    "dagobert": r"dagober",
    "thierry": r"theuderic|theoderic|theodoric|teuderic|theodric",
    "chilperic": r"chilperic|hilperic",
    "sigebert": r"sigiber|sigeber",
    "eudes": r"odo|oddo",
    "raoul": r"rodulf|radulf|roudolf|rudolf|rodolph|rodulph",
    "robert": r"robert|rotbert|rodbert",
    "hugues": r"hugo",
    "philippe": r"philipp|phylipp|phillip",
    "henri": r"henric|heinric|hainric|enric",
    "otton": r"otto|oddo",
    "conrad": r"conrad|chuonrad|chonrad|cuonrad|chunrad",
    "arnoul": r"arnulf|arnolf",
    "zwentibold": r"zuentebol|zwentebol|zuendibold|zuentibold|zwentibol",
    "boson": r"boso",
    "berenger": r"berengar",
    "gui": r"wido|guido",
    "lambert": r"lambert",
    "carolus": r"karol|carol",
}
MONTHS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
          "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "décembre": 12, "decembre": 12}
MONTH_RX = "|".join(sorted(MONTHS, key=len, reverse=True))
DAY_MONTH = re.compile(r"\b(\d{1,2})(?:er)?\s+(" + MONTH_RX + r")\b", re.I)
GENERIC = set("""saint sainte saints abbaye eglise église monastere monastère roi reine comte eveque évêque archeveque
abbe abbé moines religieux chanoines biens terre terres villa villas fisc donation confirmation confirme donne
accorde concede concède immunite immunité diplome diplôme precepte précepte faite fait faites par pour dans avec
sous entre leurs leur ainsi celle celui dont avoir notre nostra nostri regis regni anno domini sancti sancte
sanctae ecclesie ecclesiae monasterii abbas abbatis episcopus comes""".split())
YEAR_HEADER = re.compile(r"(?<![\d,.])(\d{3,4})(?![\d])")
YEAR_MARGIN = re.compile(r"\bAn(?:no)?\.\s*(\d{3,4})\b")
YEAR_INC = re.compile(r"incarnation\w*\s+(?:\w+\s+){0,3}?([MDCLXVImdclxvi][MDCLXVImdclxvi.]{2,})", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


NAMES_STOP: set[str] = set()       # prénoms et surnoms des souverains, remplis dans main()
EPITHETS = set(norm(w)[:5] for w in """Auguste Chauve Simple Pieux Débonnaire Germanique Bègue Gros Fainéant Bref
Grand Aveugle Jeune Hutin Long Bel Hardi Saint Louis Philippe Charles Francs France Français Empereur Impératrice Roi Reine
Lorraine Provence Bourgogne Aquitaine Italie Germanie Francie Neustrie Austrasie""".split())
GENERIC5 = set(norm(w)[:5] for w in GENERIC) | set(norm(w)[:5] for w in """possessions présence présentation propriété
bénéfice restitue restitution reconnaître constitue appartenant successeur serviteurs ordonnance ordonne protection
ailleurs demande prière confirmé confirmant habitants droits droit coutumes rente revenus nourriture entretien
Paris acte ville villeneuve""".split())
# prénoms courants : indice trop faible à eux seuls (« Guillaume », « Pierre »)
FIRSTNAMES = set(norm(w)[:5] for w in """Guillaume Pierre Jean Hugues Hugo Robert Simon Gautier Geoffroy Thomas Adam
Bernard Renaud Raoul Mathieu André Étienne Richard Thibaud Henri Garnier Gilles Nicolas Martin Jacques Gui Guy Eudes
Baudouin Gérard Girard Roger Raymond Raimond Arnoul Albert Herbert Hervé Thierry Jeanne Marie Agnès Mathilde Alix
Isabelle Marguerite Élisabeth Adèle Berthe""".split())


def keys(text: str, proper_only: bool = False) -> set[str]:
    """Préfixes de cinq lettres des mots distinctifs ; ``proper_only`` : noms propres seulement."""
    out = set()
    for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", text):
        if proper_only and not w[0].isupper():
            continue
        n = norm(w)[:5]
        if len(n) < 4 or n in GENERIC5 or n in EPITHETS or n in NAMES_STOP or n in FIRSTNAMES:
            continue
        out.add(n)
    return out


YEAR_LINE = re.compile(r"(?:^|\n|\.\s)\s*\[?\s*(\d{3,4})\s*\]?\s*(?:[,.]|\s+(?:du|vers|avant|après|janv|févr|mars|avril|mai|juin|juil|août|sept|oct|nov|déc|\d{1,2}\s)|\s*$)", re.I | re.M)


def act_years(a: dict, header: str, text: str) -> list[int]:
    """Années de l'acte : ligne de date de l'éditeur (« 917, 28 mai », « 1190, du 25 mars… »), note
    marginale (« An. 884 »), année de l'incarnation dans la date de l'acte. Les années citées ailleurs
    dans le commentaire ne sont pas prises."""
    ys = []
    for m in YEAR_LINE.finditer(header[-1500:]):
        v = int(m.group(1))
        if 480 <= v <= 1380:
            ys.append(v)
    for m in YEAR_MARGIN.finditer(text[:3000]):
        v = int(m.group(1))
        if 480 <= v <= 1380:
            ys.append(v)
    for m in YEAR_INC.finditer(text):
        v = roman_to_int(m.group(1).replace(".", "").upper())
        if v and 480 <= v <= 1380:
            ys.append(v)
    seen = []
    for y in ys:
        if y not in seen:
            seen.append(y)
    return seen[:4]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--acts", default=str(ROOT / "data" / "acts" / "acts.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "research" / "acts" / "act_witness_links.jsonl"))
    a = ap.parse_args(argv)
    con = sqlite3.connect(a.db)
    sov_name = {sid: (name or "") for sid, name in con.execute("SELECT id, name FROM sovereign")}
    for nm in sov_name.values():
        for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", nm):
            NAMES_STOP.add(norm(w)[:5])
    kacts = []
    for lid, sid, dtext, year, analysis in con.execute(
            "SELECT id, sovereign_id, date_text, year, analysis FROM legal_act WHERE year IS NOT NULL"):
        first = norm((sov_name.get(sid) or "").split(" ")[0]) if sid else ""
        rx = LATIN.get(first)
        dm = DAY_MONTH.search(dtext or "")
        kacts.append({"id": lid, "sovereign_id": sid, "year": year, "latin": re.compile(rx, re.I) if rx else None,
                      "daymonth": (int(dm.group(1)), MONTHS[norm(dm.group(2))]) if dm else None,
                      "date_text": dtext or "", "keys": keys(analysis or "", proper_only=True)})
    by_year = collections.defaultdict(list)
    for k in kacts:
        by_year[k["year"]].append(k)
    wit = collections.defaultdict(list)
    for wid, lid in con.execute("SELECT id, legal_act_id FROM witness"):
        wit[lid].append(wid)

    acts = [json.loads(l) for l in open(a.acts, encoding="utf-8")]
    # candidats : pour chaque acte Karolin, le meilleur acte extrait ; puis unicité dans les deux sens
    cand = collections.defaultdict(list)
    for x in acts:
        header, text = x.get("header_raw") or x.get("header") or "", x.get("text") or ""
        name = (x.get("intitulatio") or text[:300])
        ys = act_years(x, header, text)
        xk = keys(header) | keys(text[:1500])
        hz = header[-1500:]
        hdm = set()
        for m in DAY_MONTH.finditer(hz):
            near = hz[max(0, m.start() - 40):m.end() + 40]
            for yy in re.findall(r"(?<!\d)(\d{3,4})(?!\d)", near):
                hdm.add(((int(m.group(1)), MONTHS[norm(m.group(2))]), int(yy)))
        for y in ys:
            for dy in (0, -1, 1):
                for k in by_year.get(y + dy, ()):
                    if k["latin"] is not None and not k["latin"].search(name):
                        continue
                    ev, score = [f"année {y + dy}" + ("" if dy == 0 else " (écart d'un an)")], -0.5 * abs(dy)
                    if k["latin"] is not None:
                        ev.append("souverain compatible")
                    if k["daymonth"] and (k["daymonth"], y + dy) in hdm:
                        score += 3
                        ev.append("même jour et mois dans l'en-tête")
                    common = sorted(k["keys"] & xk)
                    score += min(4, len(common)) if len(common) >= 2 else 0
                    if common:
                        ev.append("mots communs : " + ", ".join(common[:8]))
                    cand[k["id"]].append((score, x["id"], ev))
    links = []
    best_for_act = collections.defaultdict(list)
    for lid, L in cand.items():
        L = sorted({c[1]: c for c in sorted(L)}.values(), reverse=True)     # un score par acte extrait
        top = L[0]
        second = L[1][0] if len(L) > 1 else -9
        if top[0] >= 2 and top[0] - second >= 1:
            best_for_act[top[1]].append((top[0], lid, top[2], second))
    for aid, L in best_for_act.items():
        L.sort(reverse=True)
        if len(L) > 1 and L[0][0] - L[1][0] < 1:
            continue                                                   # deux actes Karolin pour un acte extrait
        score, lid, ev, second = L[0]
        links.append({"act_id": aid, "legal_act_id": lid, "witness_ids": wit.get(lid, []), "score": score,
                      "runner_up_score": second, "evidence": ev, "strength": "probable (métadonnées)"})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for l in sorted(links, key=lambda r: -r["score"]):
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(json.dumps({"acts": len(acts), "karolin_acts_with_year": len(kacts), "links": len(links),
                      "karolin_acts_linked": len({l['legal_act_id'] for l in links}),
                      "witnesses_reached": len({w for l in links for w in l['witness_ids']}),
                      "score_hist": dict(collections.Counter(int(l['score']) for l in links))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
