"""Pertinence de chaque page de littérature pour le domaine KAROLIN (continuation §6 et §10).

Les volumes entiers d'Internet Archive, comme une année de la *Bibliothèque de l'École des chartes*
ou de la *Revue belge*, contiennent des articles hors du domaine. Leurs pages pèsent alors autant
que celles d'une édition de diplômes. Ce module donne à chaque page un score de pertinence
déterministe, publié avec ses indices :

- **termes du domaine**, par 1 000 mots : diplomatique, chancellerie, sceaux, paléographie, en
  français, latin, allemand et anglais. Les termes forts comptent double ;
- **formules d'actes** latines : invocation, recognition, clause de date, « Signum » ;
- **souverains** du périmètre : formes françaises et latines ;
- **pénalités** : marqueurs hors période (années 1500–1999, vocabulaire moderne).

Paliers, sur le score **lissé** (moyenne de la page et de ses deux voisines de chaque côté, dans la
même publication : un article ne change pas de sujet à chaque page, une table ou un index isolé non plus) :

| Palier | Seuil |
|---|---|
| `coeur` | score ≥ 12 |
| `pertinent` | score ≥ 4 |
| `peripherique` | score ≥ 1 |
| `hors_sujet` | score < 1 |

Plancher par publication, mesuré et non déclaré : quand au moins la moitié des pages d'une publication
sont pertinentes au score brut, aucune de ses pages ne descend sous `pertinent` (calendriers, tables,
index d'un manuel de diplomatique). Une publication pertinente pour au moins un cinquième de ses
pages, ou classée comme édition de sources ou ouvrage de référence, ne descend pas sous
`peripherique`. Les seuils sont fixés sur un échantillon annoté (calibration), corrigés sur un second
(développement) et mesurés sur un troisième, jamais vu (test) : evaluation/relevance/.

Usage : python -m karolin.training.relevance [--db knowledge/karolin.db] → data/training/relevance_pages.jsonl,
        research/training/relevance_summary.json ; ``--eval`` mesure les paliers sur evaluation/relevance/.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

STRONG = re.compile(r"\b(?:diplomatique|diplôme|diplomes?|diplomata|diplomatum|chancelleri\w*|chancelier|cancellari\w*|"
                    r"archicancellari\w*|archichapelain|archicapellan\w*|notaire|notarius|recognovit|recognovi|"
                    r"recognition|souscription|subscriptio\w*|monogramm\w*|sceaux?|sigill\w*|scellé\w*|bulle|"
                    r"contre-sceau|matrice|charte\w*|cartulaire\w*|chartulari\w*|vidimus|précepte|praecept\w*|"
                    r"immunit\w*|mérovingien\w*|carolingien\w*|capétien\w*|paléograph\w*|minuscule|caroline|"
                    r"tironien\w*|chrismon|ruche|urkunde\w*|kanzlei\w*|siegel\w*|diplom\w*|urkundenlehre|"
                    r"actum|indictione|regnante|signum)\b", re.I)
MEDIUM = re.compile(r"\b(?:original\w*|copie|cote|archives?\s+nationales|parchemin|écriture|scribe|donation|"
                    r"confirmation|privilège|fisc|villa|pagus|faux|falsification|interpolation|apparat|regeste\w*|regesta|"
                    r"mgh|bouquet|tardif|lauer|karolorum|francorum|charter|seal|chancery|kaiser|abtei|kloster|palatio|"
                    r"palatium|episcop\w*|abbas|ecclesi\w*|regis|rex|imperator)\b", re.I)
# vocabulaire général (roi, comte, cour…) : présent dans toute l'histoire de France, faible indice du domaine
GENERIC = re.compile(r"\b(?:roi|reine|regina|empereur|comte|évêque|abbaye|monast\w*|cour|palais|tradition|édition|"
                     r"könig\w*)\b", re.I)
# fin du Moyen Âge et époque moderne (après 1364) : hors du périmètre chronologique
LATE_YEAR = re.compile(r"\b1(?:3[7-9]\d|4\d\d)\b")
LATE = re.compile(r"\b(?:charles\s+(?:vi|vii|viii|ix)\b|louis\s+(?:xi|xii|xiii|xiv|xv|xvi)\b|françois\s+i(?:er)?\b|henri\s+(?:ii|iii|iv)\b|"
                  r"jean\s+sans\s+peur|philippe\s+le\s+bon|charles\s+le\s+téméraire|jeanne\s+d['’]arc|armagnac\w*|"
                  r"bourguignons|xv[e]?\s+siècle|xv\s+s\.|connétable\s+de\s+richemont|la\s+trémoille)", re.I)
FORMULA = re.compile(r"\b(?:in\s+nomine\s+(?:sanct|domini|dei)|divina\s+(?:ordinante|propitiante|favente)|"
                     r"gratia\s+dei\s+rex|ad\s+vicem|data\s+\w+\s+(?:kal|non|id)|in\s+dei\s+nomine\s+feliciter|"
                     r"anuli\s+nostri|manu\s+propria)\b", re.I)
SOVEREIGN = re.compile(r"\b(?:clovis|childebert|clotaire|dagobert|thierry|chilpéric|sigebert|pépin|pippin\w*|carloman\w*|"
                       r"charlemagne|karol\w*|carol\w+|hludow\w+|ludov\w+|lothaire|lothar\w*|louis\s+(?:le\s+pieux|le\s+bègue|"
                       r"le\s+germanique|d'outremer|iv|v|vi|vii|viii|ix|x)|charles\s+(?:le\s+chauve|le\s+simple|le\s+gros|"
                       r"martel|iv|v)|eudes|raoul|hugues\s+capet|robert\s+(?:le\s+pieux|ii)|henri\s+ier|philippe\s+(?:ier|"
                       r"auguste|le\s+bel|iii|iv|v|vi)|otton\w*|otto|konrad|conrad|arnulf|zwentibold|boson)\b", re.I)
MODERN_YEAR = re.compile(r"\b1[5-9]\d\d\b")
MODERN = re.compile(r"\b(?:révolution\w*|napoléon\w*|industri\w*|ouvrier\w*|socialis\w*|parlementaire\w*|"
                    r"colonial\w*|capitalis\w*|bourse|chemin\s+de\s+fer|xviii[e]?\s+siècle|xix[e]?\s+siècle|"
                    r"xvii[e]?\s+siècle|xvi[e]?\s+siècle|renaissance|réforme\s+protestante|luther|calvin|"
                    r"homère|sanskrit|sanscrit|égyptien\w*|assyri\w*|grec\s+ancien|philologie\s+classique)\b", re.I)
TIERS = (("coeur", 12.0), ("pertinent", 4.0), ("peripherique", 1.0), ("hors_sujet", float("-inf")))
FLOOR_CATEGORIES = {"édition de sources", "ed", "ouvrage de référence"}
TIER_WEIGHT = {"coeur": 1.0, "pertinent": 1.0, "peripherique": 0.25, "hors_sujet": 0.0}


def score_page(text: str) -> dict:
    words = max(1, len(text.split()))
    k = 1000.0 / words
    s, m, f, v = (len(STRONG.findall(text)), len(MEDIUM.findall(text)), len(FORMULA.findall(text)),
                  len(SOVEREIGN.findall(text)))
    g = len(GENERIC.findall(text))
    my, mo = len(MODERN_YEAR.findall(text)), len(MODERN.findall(text))
    ly, lt = len(LATE_YEAR.findall(text)), len(LATE.findall(text))
    score = k * (2 * s + 0.5 * m + 0.15 * g + 2 * f + 1.5 * v) - k * (1.0 * my + 2.0 * mo + 0.5 * ly + 2.0 * lt)
    return {"score": round(score, 2), "strong": s, "medium": m, "generic": g, "formula": f, "sovereign": v,
            "modern_year": my, "modern": mo, "late_year": ly, "late": lt, "words": words}


RELEVANT = ("coeur", "pertinent")
ORDER = {"hors_sujet": 0, "peripherique": 1, "pertinent": 2, "coeur": 3}
WINDOW = 2              # voisines de chaque côté pour le lissage
SHARE_STRONG = 0.5      # part de pages pertinentes (score brut) au-delà de laquelle le plancher est `pertinent`
SHARE_WEAK = 0.2        # … au-delà de laquelle le plancher est `peripherique`


def raw_tier(score: float) -> str:
    return next(name for name, th in TIERS if score >= th)


def tier(score: float, category: str | None, floor: str = "hors_sujet") -> str:
    """Palier d'une page : seuils sur ``score``, puis plancher de la publication."""
    t = raw_tier(score)
    if category in FLOOR_CATEGORIES and ORDER[floor] < ORDER["peripherique"]:
        floor = "peripherique"
    return t if ORDER[t] >= ORDER[floor] else floor


def assign_publication(pages: list[tuple[int, dict]], category: str | None) -> tuple[list[dict], float]:
    """``pages`` = [(numéro, score_page(...))] dans l'ordre des pages ; renvoie les enregistrements et la part pertinente."""
    raw = [sc["score"] for _, sc in pages]
    n = len(raw)
    share = sum(raw_tier(x) in RELEVANT for x in raw) / n if n else 0.0
    floor = "pertinent" if share >= SHARE_STRONG else ("peripherique" if share >= SHARE_WEAK else "hors_sujet")
    out = []
    for i, (page, sc) in enumerate(pages):
        nb = raw[max(0, i - WINDOW): i + WINDOW + 1]
        smooth = 0.5 * raw[i] + 0.5 * sum(nb) / len(nb)
        out.append({"page": page, "tier": tier(smooth, category, floor), "raw_tier": raw_tier(raw[i]),
                    "smoothed": round(smooth, 2), **sc})
    return out, share


def evaluate(pages_path: Path, gold_path: Path) -> dict:
    """Matrices de confusion des paliers contre les étiquettes R (pertinent), P (périphérique), H (hors sujet)."""
    gold = [json.loads(l) for l in gold_path.open(encoding="utf-8")]
    want = {(g["publication_id"], g["page"]) for g in gold}
    got = {}
    with pages_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r["publication_id"], r["page"]) in want:
                got[(r["publication_id"], r["page"])] = r["tier"]
    res = {}
    for sample in sorted({g["sample"] for g in gold}):
        conf = collections.Counter((g["label"], got.get((g["publication_id"], g["page"]), "absent"))
                                   for g in gold if g["sample"] == sample)
        tp = sum(v for (l, t), v in conf.items() if l == "R" and t in RELEVANT)
        fp = sum(v for (l, t), v in conf.items() if l != "R" and t in RELEVANT)
        fn = sum(v for (l, t), v in conf.items() if l == "R" and t not in RELEVANT)
        hp = sum(v for (l, t), v in conf.items() if l == "H" and t != "hors_sujet")
        nh = sum(v for (l, _), v in conf.items() if l == "H")
        res[sample] = {"pages": sum(conf.values()),
                       "relevant_precision": round(tp / max(1, tp + fp), 3),
                       "relevant_recall": round(tp / max(1, tp + fn), 3),
                       "R_in_hors_sujet": sum(v for (l, t), v in conf.items() if l == "R" and t == "hors_sujet"),
                       "H_kept_with_weight": f"{hp}/{nh}",
                       "confusion": {l: {t: conf[(l, t)] for t in ("coeur", "pertinent", "peripherique", "hors_sujet")}
                                     for l in "RPH"}}
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "relevance_pages.jsonl"))
    ap.add_argument("--eval", action="store_true", help="mesurer les paliers déjà calculés sur evaluation/relevance/")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.eval:
        res = evaluate(out, ROOT / "evaluation" / "relevance" / "relevance_gold.jsonl")
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    con = sqlite3.connect(a.db)
    cats = {pid: c for pid, c in con.execute("SELECT id, category FROM publication")}
    titles = {pid: (t or "") for pid, t in con.execute("SELECT id, title FROM publication")}
    per_pub = collections.defaultdict(collections.Counter)
    words_by = collections.defaultdict(collections.Counter)
    shares = {}
    out.parent.mkdir(parents=True, exist_ok=True)

    def flush(pid, pages, f):
        recs, shares[pid] = assign_publication(pages, cats.get(pid))
        for r in recs:
            per_pub[pid][r["tier"]] += 1
            words_by[pid][r["tier"]] += r["words"]
            f.write(json.dumps({"publication_id": pid, **r}, ensure_ascii=False) + "\n")

    with out.open("w", encoding="utf-8") as f:
        cur, pages = None, []
        for pid, page, text in con.execute("SELECT publication_id, page, text FROM literature_page "
                                           "ORDER BY publication_id, page"):
            if pid != cur and pages:
                flush(cur, pages, f)
                pages = []
            cur = pid
            pages.append((page, score_page(text or "")))
        if pages:
            flush(cur, pages, f)
    pubs = {}
    for pid, c in per_pub.items():
        n = sum(c.values())
        pubs[pid] = {"title": titles.get(pid, "")[:100], "category": cats.get(pid), "pages": n,
                     "raw_relevant_share": round(shares[pid], 3), "tiers": dict(c),
                     "relevant_share": round((c["coeur"] + c["pertinent"]) / n, 3),
                     "words_by_tier": dict(words_by[pid])}
    tot, totw = collections.Counter(), collections.Counter()
    for pid in pubs:
        tot.update(per_pub[pid])
        totw.update(words_by[pid])
    summ = {"pages": sum(tot.values()), "tiers_pages": dict(tot), "tiers_words": dict(totw),
            "weights": TIER_WEIGHT, "thresholds": {n: th for n, th in TIERS if th != float("-inf")},
            "smoothing_window": WINDOW, "publication_floor": {"pertinent_if_share_ge": SHARE_STRONG,
                                                               "peripherique_if_share_ge": SHARE_WEAK,
                                                               "peripherique_categories": sorted(FLOOR_CATEGORIES)},
            "by_publication": dict(sorted(pubs.items(), key=lambda x: x[1]["relevant_share"]))}
    (ROOT / "research" / "training" / "relevance_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1),
                                                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "by_publication"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
