"""Moteur explicatif (tâche R1, cahier §17.1 et §18.1) : dossiers d'enquête versionnés et vérifiés.

Un dossier part d'une **spécification** (research/dossiers/specs/<id>.json) qui décrit la formule
étudiée et ses variantes, sans réponse attendue. Le moteur :

1. relève **exhaustivement** les attestations de la formule dans toute la mémoire exacte (pages de
   littérature : éditions de sources et études ; notices des témoins), avec citation exacte et page ;
2. découpe la clause (du dernier séparateur de phrase jusqu'à l'ancre), en extrait les champs
   (souscripteur, supérieur « ad vicem », défunt nommé, souverain du *Signum* voisin) et les
   **facettes** (mentions de décès, d'ordre royal, de remplacement…) ;
3. regroupe les occurrences d'un même acte (le même acte est imprimé dans plusieurs éditions) par
   similarité de la clause et de la date qui suit (union-find, 5-grammes de caractères) : on compte
   des **actes**, pas des impressions — ce sont les groupes d'indépendance du vérificateur (V6) ;
4. rassemble l'**historiographie** : passages des études où le vocabulaire de la question co-occurre ;
5. confronte des **hypothèses concurrentes** (explications ordinaires comprises) à des tests
   calculés sur les attestations : co-occurrence (Fisher exact), concentration sur un souscripteur
   (test de permutation), répartition par souverain et par publication, transmission (édition /
   étude, original / copie), renvois croisés entre champs (le défunt est-il ailleurs le supérieur
   « ad vicem » ?) ; chaque test a un critère écrit à l'avance et un verdict « compatible »,
   « non compatible » ou « indécidable » (effectif insuffisant) ;
6. soumet chaque proposition au **vérificateur déterministe** V1–V6 (existence, citation exacte
   à la page, statut, indépendance) et n'écrit que des propositions vérifiées ; les hypothèses
   restent étiquetées comme telles.

Aucun modèle génératif n'intervient : le dossier est une base de preuves vérifiables que le LLM
(L1) ou Claude interprète ensuite sous contrôle du vérificateur. Les citations sont bornées à
300 caractères (droit de courte citation ; le texte intégral reste hors dépôt).

Sortie : research/dossiers/<id>/v<N>.json et v<N>.md (N croissant ; la version précédente est
conservée et comparée).
Usage : python -m karolin.engine.dossier research/dossiers/specs/P4_recognitions.json [--db knowledge/karolin.db]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import random
import re
import sqlite3
import subprocess
import unicodedata
from pathlib import Path

from karolin.epistemic.context import ADMISSIBLE_DEFAULT, classify as classify_context
from karolin.epistemic.verifier import Verifier

ROOT = Path(__file__).resolve().parents[3]
QUOTE_MAX = 300
EDITION_CATS = {"ed", "édition de sources"}
EDITION_TITLE = re.compile(r"recueil des actes|monumenta|diplomata|\bacta\b|layettes|ordonnances des ro|regest|"
                           r"recueil des historiens|chartularium|cartulaire|urkunden|capitularia|chartae latinae|"
                           r"catalogue des actes|diplomes|diplômes|diplomatum", re.I)


# ---------------------------------------------------------------- normalisation
def _q(t: str) -> str:
    """Citation insérée dans un énoncé « … » : ses propres guillemets deviennent “ ” (même forme normalisée)."""
    return (t or "").replace("«", "“").replace("»", "”")


def fold(s: str) -> str:
    """Forme de comparaison tolérante à l'OCR : minuscules, sans diacritiques, j→i, v→u, lettres seules."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.translate(str.maketrans({"j": "i", "v": "u", "0": "o", "1": "l", "æ": "ae", "œ": "oe"}))
    return re.sub(r"[^a-z]+", " ", s).strip()


def grams(s: str, n: int = 5) -> set:
    s = fold(s).replace(" ", "")
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


SIGNUM_NAMES = {
    "karol": "Karolus", "carol": "Karolus", "hludou": "Ludovicus", "ludou": "Ludovicus", "lodou": "Ludovicus",
    "hludow": "Ludovicus", "ludow": "Ludovicus", "pipin": "Pippinus", "pippin": "Pippinus",
    "lothar": "Lotharius", "hlothar": "Lotharius", "karloman": "Karlomannus", "carloman": "Karlomannus",
    "odon": "Odo", "rodulf": "Rodulfus", "rodulph": "Rodulfus", "radulf": "Rodulfus", "boson": "Boso",
    "arnulf": "Arnulfus", "zuendebold": "Zwentiboldus", "hugon": "Hugo", "robert": "Robertus",
    "rotbert": "Robertus", "heinric": "Henricus", "henric": "Henricus", "philipp": "Philippus",
    "otton": "Otto", "chuonrad": "Conradus", "conrad": "Conradus", "berengar": "Berengarius",
    "widon": "Wido", "lambert": "Lambertus", "childebert": "Childebertus", "chlothachar": "Chlotharius",
    "dagobert": "Dagobertus", "theuderic": "Theodericus", "chlodou": "Chlodoveus", "chilperic": "Chilpericus",
}


def signum_family(name: str | None) -> str | None:
    if not name:
        return None
    f = fold(name)
    for k, v in SIGNUM_NAMES.items():
        if f.startswith(fold(k)):
            return v
    return None


# ---------------------------------------------------------------- relevé des attestations
class Corpus:
    def __init__(self, db: str):
        self.con = sqlite3.connect(db)
        self.pubs = {pid: {"title": t or "", "authors": a or "", "year": y, "category": c or ""}
                     for pid, t, a, y, c in self.con.execute("SELECT id, title, authors, year, category FROM publication")}
        sov = collections.defaultdict(set)
        for pid, s in self.con.execute("SELECT publication_id, sovereign_id FROM publication_sovereign"):
            sov[pid].add(s)
        self.pub_sov = {p: next(iter(s)) for p, s in sov.items() if len(s) == 1}

    def is_edition(self, pid: str) -> bool:
        p = self.pubs.get(pid) or {}
        return p.get("category") in EDITION_CATS or bool(EDITION_TITLE.search(p.get("title", "")))

    def pages(self, likes: list[str]):
        where = " OR ".join("text LIKE ?" for _ in likes)
        yield from self.con.execute(f"SELECT publication_id, page, label, text FROM literature_page WHERE {where}", likes)


def clause_of(text: str, a0: int, a1: int, spec: dict) -> tuple[int, int]:
    """Bornes de la clause : du dernier séparateur de phrase (à au moins un mot de l'ancre), sans
    dépasser `max_words` mots avant l'ancre, jusqu'à la fin de l'ancre, étendue au complément
    immédiat (« et subscripsi »)."""
    before = spec["clause"].get("before", 260)
    lo = max(0, a0 - before)
    seg = text[lo:a0]
    cuts = [m.end() for m in re.finditer(spec["clause"].get("boundary", r"[.:;!?]\s"), seg)]
    start = lo
    for c in reversed(cuts):
        if len(re.findall(r"[A-Za-zÀ-ÿ]{2,}", seg[c:])) >= 1:
            start = lo + c
            break
    words = list(re.finditer(r"\S+", text[start:a0]))
    mw = spec["clause"].get("max_words", 18)
    if len(words) > mw:
        start += words[-mw].start()
    tail = re.match(spec["clause"].get("tail", r"(?:\s*,?\s*et\s+s[uv]bs\w*)?"), text[a1:a1 + 40])
    end = a1 + (tail.end() if tail else 0)
    if end - start > QUOTE_MAX:
        start = end - QUOTE_MAX
        sp = text.find(" ", start)
        start = sp + 1 if 0 <= sp < a0 else start
    return start, end


MONTHS = ("ianuar", "februar", "mart", "april", "mai", "iun", "iul", "august", "septemb", "octob", "nouemb", "decemb", "kal", "non", "id")


def subscriber_of(before_anchor: str, stop: set) -> str | None:
    """Souscripteur : premier nom propre de la clause (crochets éditoriaux retirés ; mots en
    capitales, initiales, formules d'ouverture et noms de mois ignorés ; « Ego X » → X)."""
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", before_anchor)
    for w in re.findall(r"[A-Za-zÀ-ÿ]+", t):
        if len(w) < 3 or not w[0].isupper() or sum(ch.isupper() for ch in w) > 1:
            continue
        f = fold(w)
        if f in stop or f.startswith(MONTHS):
            continue
        return w
    return None


def subscriber_initial(before_anchor: str) -> str | None:
    """Souscripteur abrégé par l'éditeur (« W. recognovi ») : initiale juste avant l'ancre."""
    m = re.search(r"(?<![A-Za-z])([A-Z])\.\s*$", before_anchor)
    return m.group(1) + "." if m else None


def grammar_ok(between: str, vocab: tuple, max_unknown: int) -> bool:
    """La suite des mots entre le souscripteur et l'ancre n'emploie que le vocabulaire d'une clause
    de recognition (titres, « ad vicem », ordre, décès, noms propres), à `max_unknown` mots près
    (bruit d'OCR). Écarte les passages narratifs ou dispositifs qui se terminent par l'ancre."""
    exact = {v for v in vocab if len(v) <= 3}
    prefixes = tuple(v for v in vocab if len(v) > 3) or ("\0",)
    unknown = 0
    for w in re.findall(r"[A-Za-zÀ-ÿ]+", between):
        if len(w) < 2 or w[0].isupper():
            continue
        f = fold(w)
        if f not in exact and not f.startswith(prefixes):
            unknown += 1
    return unknown <= max_unknown


def ocr_variant(s: str) -> str:
    """Variante pour les impressions anciennes : s long lu f ou J entre minuscules (« juJJione »)."""
    return re.sub(r"(?<=[a-z])[fJſ](?=[a-zJſ])|(?<=[a-zJſ])[J](?=[a-z])", "s", s)


def is_scholarly(clause: str, stop_fr: re.Pattern) -> bool:
    """Formule citée dans un discours savant moderne (≥ 2 mots outils français, allemands ou anglais)."""
    return len(stop_fr.findall(clause)) >= 2


def extract(corpus: Corpus, spec: dict) -> list[dict]:
    anchor = re.compile(spec["anchor"]["regex"], re.I)
    excl = re.compile(spec["anchor"]["exclude"], re.I) if spec["anchor"].get("exclude") else None
    excl_after = re.compile(spec["anchor"]["exclude_after"], re.I) if spec["anchor"].get("exclude_after") else None
    facets = {k: re.compile(v, re.I) for k, v in spec["facets"].items()}
    fields = {k: re.compile(v) for k, v in spec.get("fields", {}).items()}
    signum = re.compile(spec["signum"]) if spec.get("signum") else None
    sub_stop = {fold(w) for w in spec.get("subscriber_stop", [])}
    vocab = tuple(fold(w) for w in spec.get("clause_vocabulary", []))
    stop_mod = re.compile(spec.get("modern_stopwords", r"\b(?:le|la|les|des|du|un|une|ou|est|avec|mots|formule|der|die|das|und|ist|the|and|of)\b"), re.I)
    occ = []
    if spec.get("mode") == "window":
        return extract_window(corpus, spec, anchor, facets)
    for pid, page, label, text in corpus.pages(spec["anchor"]["prefilter_like"]):
        for m in anchor.finditer(text):
            s, e = clause_of(text, m.start(), m.end(), spec)
            clause = text[s:e]
            if (excl and excl.search(clause)) or (excl_after and excl_after.match(text, m.end(), m.end() + 40)):
                continue
            before = text[s:m.start()]
            sub = subscriber_initial(before) or subscriber_of(before, sub_stop)
            gram = bool(sub) and grammar_ok(before[before.find(sub.rstrip(".")) + len(sub):] if sub in before else before,
                                           vocab, spec["clause"].get("max_unknown", 2))
            kind = ("mention_savante" if is_scholarly(clause, stop_mod) else
                    ("attestation" if gram else "fragment"))
            ctx = classify_context(text, m.start(), m.end(), edition=corpus.is_edition(pid), clause=(s, e))
            rec = {"source": "publication", "publication_id": pid, "page": page, "label": label, "kind": kind,
                   "context": ctx["class"], "context_signals": ctx["signals"],
                   "edition": corpus.is_edition(pid), "quote": clause.strip(),
                   "facets": sorted(k for k, r in facets.items() if r.search(clause) or r.search(ocr_variant(clause))),
                   "fields": {}, "after": text[e:e + 120], "pub_sovereign": corpus.pub_sov.get(pid)}
            if sub:
                rec["fields"]["subscriber"] = sub
            for k, r in fields.items():
                fm = r.search(clause) or r.search(ocr_variant(clause))
                if fm:
                    rec["fields"][k] = fm.group(1)
            if signum:
                sm = list(signum.finditer(text[max(0, s - 250):s]))
                if sm:
                    rec["fields"]["signum"] = sm[-1].group(1)
            rec["signum_family"] = signum_family(rec["fields"].get("signum"))
            occ.append(rec)
    # notices des témoins (mémoire exacte) : mêmes facettes sur les champs textuels
    wf = spec.get("witness_regex")
    if wf:
        wr = re.compile(wf, re.I)
        for wid, year, sov, orig, notes, comm, raw in corpus.con.execute(
                "SELECT id, year, sovereign_id, is_original, notes, commentary, raw_json FROM witness"):
            t = " ".join(str(x) for x in (notes, comm, raw) if x)
            for m in wr.finditer(t):
                q = m.group(0).strip()[:QUOTE_MAX]
                occ.append({"source": "witness", "kind": "attestation", "witness_id": wid, "year": year, "sovereign_id": sov,
                            "is_original": orig, "quote": q, "edition": False,
                            "facets": sorted(k for k, r in facets.items() if r.search(q)),
                            "fields": {k: fm.group(1) for k, r in fields.items() if (fm := r.search(q))},
                            "after": "", "pub_sovereign": None, "signum_family": None})
    return occ


def window_quote(text: str, a0: int, a1: int, w: int) -> str:
    lo, hi = max(0, a0 - w), min(len(text), a1 + w)
    while lo > 0 and lo > a0 - w - 20 and not text[lo - 1].isspace():
        lo -= 1
    q = text[lo:hi]
    return q[:QUOTE_MAX] if len(q) > QUOTE_MAX else q


BIBLIO_REF = re.compile(r"(?:\b(?:1[5-9]\d\d|20[0-2]\d)\)|\(\s*(?:1[5-9]\d\d|20[0-2]\d)\s*\)|\b(?:1[5-9]\d\d|20[0-2]\d)\s*,\s*p\.|\bpp?\.\s*\d+\s*[-–]\s*\d+|\b[A-ZÄÖÜÉ]{3,}\s+(?:1[5-9]\d\d|20[0-2]\d)\b)")


def is_bibliography(q: str) -> bool:
    """Liste de références (« (Göttingen 1972) 328-347 », « 1971, p. ») : pas une description."""
    return len(BIBLIO_REF.findall(q)) >= 3


def extract_window(corpus: Corpus, spec: dict, anchor: re.Pattern, facets: dict) -> list[dict]:
    """Mode « fenêtre » (passages descriptifs, pas de formule) : une unité par page de littérature
    (la fenêtre la plus riche en facettes focales autour de l'ancre) et une unité par fiche de la
    mémoire exacte (`records` : table, champs). Les associations calculées sont lexicales."""
    w = spec.get("window", 140)
    focus = set(spec["focus"])
    rel = spec.get("relevance", {})
    req = re.compile(rel["require"], re.I) if rel.get("require") else None
    rex = re.compile(rel["exclude"], re.I) if rel.get("exclude") else None
    occ = []
    for pid, page, label, text in corpus.pages(spec["anchor"]["prefilter_like"]):
        best = None
        for m in anchor.finditer(text):
            q = window_quote(text, m.start(), m.end(), w)
            fs = sorted(k for k, r in facets.items() if r.search(q) or r.search(ocr_variant(q)))
            score = (len(set(fs) & focus), len(fs))
            if best is None or score > best[0]:
                best = (score, q, fs)
        if best:
            # contrôle de pertinence : le passage doit porter sur l'objet de la question (p. ex. un sceau
            # royal) et non sur un objet voisin (sceau privé, armoiries) ; sinon il est écarté et compté
            q = best[1]
            relevant = ((not req or req.search(q) or req.search(ocr_variant(q))) and not (rex and rex.search(q))
                        and not (rel.get("exclude_bibliography") and is_bibliography(q)))
            occ.append({"source": "publication", "publication_id": pid, "page": page, "label": label,
                        "kind": "attestation" if relevant else "hors_pertinence",
                        "edition": corpus.is_edition(pid), "quote": best[1].strip(),
                        "facets": best[2], "fields": {}, "after": "", "pub_sovereign": corpus.pub_sov.get(pid),
                        "signum_family": None})
    for rs in spec.get("records", []):
        cols = rs["fields"]
        sov = rs.get("sovereign")
        sql = f"SELECT {rs.get('id', 'id')}, {', '.join(cols)}{', ' + sov if sov else ''} FROM {rs['table']}"
        allowed_sov = set(rel.get("record_sovereign_ids", [])) or None
        for row in corpus.con.execute(sql):
            rid, vals = row[0], row[1:1 + len(cols)]
            if allowed_sov is not None and sov and row[-1] not in allowed_sov:
                continue                                   # fiche hors du périmètre de la question
            texts = [str(v) for v in vals if v]
            if not texts:
                continue
            fs, quote = set(), None
            for t in texts:
                for k, r in facets.items():
                    m = r.search(t)
                    if m:
                        fs.add(k)
                        if k in focus and quote is None:
                            quote = window_quote(t, m.start(), m.end(), w)
            if not fs and not anchor.search(" ".join(texts)):
                continue
            quote = (quote or texts[0][:QUOTE_MAX]).strip()
            occ.append({"source": rs.get("ref_type", rs["table"]), "record_id": rid, "kind": "attestation",
                        "edition": False, "quote": quote, "facets": sorted(fs), "fields": {}, "after": "",
                        "pub_sovereign": row[-1] if sov else None, "signum_family": None, "is_original": None})
    return occ


def group_acts(occ: list[dict], thr: float = 0.55, focus: set = frozenset()) -> int:
    """Union-find des occurrences d'un même acte (clause + 100 caractères suivants)."""
    parent = list(range(len(occ)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    g = [grams(o["quote"] + " " + o["after"][:100]) for o in occ]
    blocks = collections.defaultdict(list)
    for i, o in enumerate(occ):
        if o["source"] != "publication":
            continue
        key = fold((o["fields"].get("subscriber") or (o["quote"].split(" ") or [""])[0]))[:4]
        blocks[key].append(i)
    for idx in blocks.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if find(i) == find(j):
                    continue
                jj = jaccard(g[i], g[j])
                same = jj >= thr
                if not same and jj >= 0.25 and not (occ[i]["edition"] and occ[j]["edition"]):
                    # re-citation d'une formule par un traité ou une étude (OCR divergent, pas de date) :
                    # même souscripteur (5 lettres) et mêmes facettes focales
                    fi = set(occ[i]["facets"]) & focus
                    same = bool(fi) and fi == set(occ[j]["facets"]) & focus and \
                        fold(occ[i]["fields"].get("subscriber", ""))[:5] == fold(occ[j]["fields"].get("subscriber", ""))[:5]
                if same:
                    parent[find(i)] = find(j)
    roots = {}
    for i, o in enumerate(occ):
        o["act"] = f"A{roots.setdefault(find(i), len(roots) + 1):05d}"
    return len(roots)


def acts_of(occ: list[dict]) -> dict:
    """Un enregistrement par acte : union des facettes, champs du témoin le plus complet, sources."""
    acts = {}
    for o in occ:
        a = acts.setdefault(o["act"], {"act": o["act"], "facets": set(), "fields": {}, "occurrences": [],
                                       "editions": 0, "studies": 0, "witness": 0, "signum_family": None,
                                       "pub_sovereign": None, "is_original": None})
        a["facets"] |= set(o["facets"])
        for k, v in o["fields"].items():
            a["fields"].setdefault(k, v)
        a["occurrences"].append(o)
        a["editions" if o["edition"] else ("witness" if o["source"] != "publication" else "studies")] += 1
        a["signum_family"] = a["signum_family"] or o.get("signum_family")
        a["pub_sovereign"] = a["pub_sovereign"] or o.get("pub_sovereign") or o.get("sovereign_id")
        if o.get("is_original") is not None:
            a["is_original"] = o["is_original"]
    for a in acts.values():
        a["facets"] = sorted(a["facets"])
    return acts


# ---------------------------------------------------------------- tests
def fisher(a, b, c, d):
    from scipy.stats import fisher_exact
    odds, p = fisher_exact([[a, b], [c, d]])
    return (None if odds != odds or odds == float("inf") else round(float(odds), 3)), float(p)


def t_cooccurrence(acts, focus, A, B, min_n=5, alpha=0.05):
    xs = list(acts.values())
    a = sum(A in x["facets"] and B in x["facets"] for x in xs)
    b = sum(A in x["facets"] and B not in x["facets"] for x in xs)
    c = sum(A not in x["facets"] and B in x["facets"] for x in xs)
    d = len(xs) - a - b - c
    odds, p = fisher(a, b, c, d)
    n = a + b
    verdict = ("indécidable (effectif insuffisant)" if n < min_n or a + c == 0 else
               ("association positive significative" if p < alpha and (odds is None or odds > 1) else
                ("association négative significative" if p < alpha else "pas d'association démontrée")))
    if n >= 1 and a == n and c == 0:
        verdict += " ; co-occurrence systématique dans les attestations relevées"
    return {"table": {"A_et_B": a, "A_sans_B": b, "B_sans_A": c, "ni_A_ni_B": d}, "odds_ratio": odds,
            "p_fisher": round(p, 6), "n_A": n, "verdict": verdict,
            "criterion": f"Fisher exact bilatéral α={alpha} ; indécidable si moins de {min_n} actes portent {A}"}


def t_concentration(acts, focus, field, min_n=5, iters=20000, seed=0):
    xs = list(acts.values())
    sel = [x for x in xs if set(focus) & set(x["facets"])]
    vals = [fold(x["fields"].get(field) or "")[:6] for x in sel if x["fields"].get(field)]
    allv = [fold(x["fields"].get(field) or "")[:6] for x in xs if x["fields"].get(field)]
    if len(vals) < min_n or not allv:
        return {"n_focus_with_field": len(vals), "verdict": "indécidable (effectif insuffisant)",
                "criterion": f"permutation : part du {field} le plus fréquent ; indécidable si moins de {min_n} actes"}
    top, cnt = collections.Counter(vals).most_common(1)[0]
    obs = cnt / len(vals)
    rnd = random.Random(seed)
    ge = sum(collections.Counter(rnd.sample(allv, len(vals))).most_common(1)[0][1] / len(vals) >= obs for _ in range(iters))
    p = (ge + 1) / (iters + 1)
    names = collections.Counter(x["fields"].get(field) for x in sel if x["fields"].get(field)).most_common(8)
    return {"n_focus_with_field": len(vals), "distinct": len(set(vals)), "top_share": round(obs, 3), "p_perm": round(p, 5),
            "most_common": names, "verdict": ("concentration significative" if p < 0.05 else "pas de concentration démontrée"),
            "criterion": f"permutation ({iters} tirages sans remise parmi tous les actes portant {field}) ; α=0,05"}


def t_distribution(acts, focus, by, min_n=5):
    xs = list(acts.values())
    tot = collections.Counter(x.get(by) or "inconnu" for x in xs)
    foc = collections.Counter(x.get(by) or "inconnu" for x in xs if set(focus) & set(x["facets"]))
    nf, nt = sum(foc.values()), sum(tot.values())
    rows = []
    for k, n in foc.most_common():
        odds, p = fisher(n, nf - n, tot[k] - n, (nt - nf) - (tot[k] - n))
        rows.append({by: k, "focus": n, "all": tot[k], "rate": round(n / tot[k], 4), "p_fisher": round(p, 5)})
    sig = [r for r in rows if r["p_fisher"] < 0.05 and r["rate"] > nf / max(nt, 1) and r[by] != "inconnu"]
    return {"n_focus": nf, "n_all": nt, "base_rate": round(nf / max(nt, 1), 4), "rows": rows,
            "verdict": ("indécidable (effectif insuffisant)" if nf < min_n else
                        ("sur-représentation significative : " + ", ".join(str(r[by]) for r in sig) if sig else
                         "pas de sur-représentation démontrée")),
            "criterion": f"Fisher exact par modalité de {by} contre le reste ; indécidable si moins de {min_n} actes focaux"}


def t_transmission(acts, focus):
    xs = list(acts.values())
    sel = [x for x in xs if set(focus) & set(x["facets"])]
    only_study = [x["act"] for x in sel if x["editions"] == 0 and x["witness"] == 0]
    orig = collections.Counter(str(x["is_original"]) for x in sel)
    base_only_study = sum(1 for x in xs if x["editions"] == 0 and x["witness"] == 0) / max(len(xs), 1)
    return {"n_focus": len(sel), "attested_only_in_studies": len(only_study), "acts_only_in_studies": only_study[:30],
            "base_rate_only_in_studies": round(base_only_study, 4), "is_original_counts": dict(orig),
            "verdict": ("indécidable (effectif insuffisant)" if not sel else
                        ("transmission exclusivement indirecte (études) : à vérifier sur les éditions et originaux"
                         if len(only_study) == len(sel) else "au moins une attestation dans une édition ou une notice")),
            "criterion": "part des actes focaux connus seulement par des études (citation indirecte) ; comparaison au taux de base"}


def t_cross_reference(acts, focus, field_a, field_b, min_n=3):
    xs = list(acts.values())
    sel = [x for x in xs if set(focus) & set(x["facets"]) and x["fields"].get(field_a)]
    idx = collections.defaultdict(list)
    for x in xs:
        if x["fields"].get(field_b):
            idx[fold(x["fields"][field_b])[:6]].append(x["act"])
    out = []
    for x in sel:
        k = fold(x["fields"][field_a])[:6]
        others = [a for a in idx.get(k, []) if a != x["act"]]
        out.append({"act": x["act"], field_a: x["fields"][field_a], f"actes_où_il_est_{field_b}": len(others),
                    "exemples": others[:10]})
    hit = sum(1 for r in out if r[f"actes_où_il_est_{field_b}"] > 0)
    return {"n": len(out), "n_matched": hit, "rows": out,
            "verdict": (f"indécidable (effectif insuffisant : {hit}/{len(out)} {field_a} nommé(s) sont ailleurs {field_b})"
                        if len(out) < min_n else f"{hit}/{len(out)} {field_a} nommé(s) sont ailleurs {field_b}"),
            "criterion": f"comparaison des formes normalisées (6 premières lettres) de {field_a} et {field_b} ; "
                         f"indécidable si moins de {min_n} actes focaux nomment {field_a}"}


TESTS = {"cooccurrence": t_cooccurrence, "concentration": t_concentration, "distribution": t_distribution,
         "transmission": t_transmission, "cross_reference": t_cross_reference}


# ---------------------------------------------------------------- historiographie
def historiography(corpus: Corpus, spec: dict, limit: int = 60) -> list[dict]:
    h = spec.get("historiography")
    if not h:
        return []
    ra, rb = re.compile(h["terms_a"], re.I), re.compile(h["terms_b"], re.I)
    rel = spec.get("relevance", {})
    req = re.compile(rel["require"], re.I) if rel.get("require") else None
    rex = re.compile(rel["exclude"], re.I) if rel.get("exclude") else None
    win = h.get("window", 300)
    out, seen = [], set()
    for pid, page, label, text in corpus.pages(h["prefilter_like"]):
        if corpus.is_edition(pid):
            continue
        for m in ra.finditer(text):
            seg_lo, seg_hi = max(0, m.start() - win), min(len(text), m.end() + win)
            mb = rb.search(text, seg_lo, seg_hi)
            if not mb:
                continue
            lo, hi = min(m.start(), mb.start()), max(m.end(), mb.end())
            lo = max(0, min(lo, hi - QUOTE_MAX) - 40) if hi - lo < QUOTE_MAX else lo
            q = text[lo:min(hi + 40, lo + QUOTE_MAX)].strip()
            ctx = text[max(0, lo - win):min(len(text), hi + win)]
            if (req and not req.search(ctx)) or (rex and rex.search(q)) or (rel.get("exclude_bibliography") and is_bibliography(q)):
                continue                               # passage hors de l'objet de la question
            key = (pid, page)
            if key in seen:
                continue
            seen.add(key)
            p = corpus.pubs.get(pid, {})
            out.append({"publication_id": pid, "page": page, "label": label, "title": p.get("title", "")[:160],
                        "authors": p.get("authors", "")[:120], "year": p.get("year"), "quote": q})
    out.sort(key=lambda r: (str(r["year"] or "9999"), r["publication_id"], r["page"]))
    return out[:limit] if limit else out


# ---------------------------------------------------------------- pistes
def leads(corpus: Corpus, focal: list[dict], fields=("subscriber", "superior", "deceased"), top: int = 6) -> list[dict]:
    """Pour chaque nom propre des actes focaux : autres pages de la mémoire qui le mentionnent
    (préfixe de 5 lettres, recherche plein texte), publications principales. Ce sont des pistes
    d'enquête (prosopographie des souscripteurs), pas des preuves."""
    out, done = [], set()
    for a in focal:
        for f in fields:
            v = a["fields"].get(f)
            k = fold(v or "").replace(" ", "")[:5]
            if not v or len(k) < 4 or (f, k) in done:
                continue
            done.add((f, k))
            rows = corpus.con.execute("SELECT publication_id, page FROM fts_literature WHERE fts_literature MATCH ?",
                                      (f'"{k}"*',)).fetchall()
            if len(rows) > 1500:                     # préfixe trop commun (« franc… ») : forme exacte
                k = fold(v).replace(" ", "")
                rows = corpus.con.execute("SELECT publication_id, page FROM fts_literature WHERE fts_literature MATCH ?",
                                          (f'"{k}"',)).fetchall()
            pubs = collections.Counter(r[0] for r in rows)
            out.append({"act": a["act"], "field": f, "name": v, "prefix": k, "pages": len(rows),
                        "publications": [{"publication_id": p, "title": corpus.pubs.get(p, {}).get("title", "")[:100],
                                          "pages": n} for p, n in pubs.most_common(top)]})
    return out


# ---------------------------------------------------------------- dossier
def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "src/karolin/engine"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return c + (" (+ modifications non validées du moteur)" if dirty else "")
    except OSError:
        return "inconnu"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build(spec: dict, db: str, out_dir: Path) -> dict:
    corpus = Corpus(db)
    occ_all = extract(corpus, spec)
    admissible = set(spec.get("admissible_contexts", ADMISSIBLE_DEFAULT))
    # contrôle de contexte : une attestation n'entre dans les statistiques que si le passage est une
    # formule dans un acte (ou une citation secondaire déclarée) et non un commentaire d'éditeur
    ctx_excluded = [o for o in occ_all if o["kind"] == "attestation" and o.get("context", "formule_dans_acte") not in admissible]
    occ = [o for o in occ_all if o["kind"] == "attestation" and o.get("context", "formule_dans_acte") in admissible]
    savantes = [o for o in occ_all if o["kind"] == "mention_savante"]
    fragments = [o for o in occ_all if o["kind"] == "fragment"]
    n_acts = group_acts(occ, spec.get("group_threshold", 0.55), set(spec["focus"]))
    acts = acts_of(occ)
    focus = spec["focus"]
    focal = [a for a in acts.values() if set(focus) & set(a["facets"])]
    vf = Verifier(db)
    version = 1 + max([int(p.stem[1:]) for p in out_dir.glob("v*.json") if p.stem[1:].isdigit()] or [0])
    tag = f"dossier:{spec['id']}:v{version}"

    # propositions : une par occurrence focale (fait attesté, citation exacte vérifiée)
    props, rejected = [], []
    for a in sorted(focal, key=lambda x: x["act"]):
        for o in a["occurrences"]:
            if o["source"] == "publication":
                ev = {"stance": "soutient", "ref_type": "publication", "ref_id": o["publication_id"],
                      "page": o["page"], "quote": o["quote"], "independence_group": a["act"],
                      "context": o.get("context")}
                kind = "information_editoriale" if o["edition"] else "interpretation_historiographique"
            else:
                ev = {"stance": "soutient", "ref_type": o["source"], "ref_id": o.get("witness_id") or o.get("record_id"),
                      "quote": o["quote"], "independence_group": a["act"]}
                kind = "information_editoriale"
            p = {"id": f"{tag}:{a['act']}:{len(props) + len(rejected) + 1}", "kind": kind, "predicate": "cite",
                 "statement": f"{'Passage' if spec.get('mode') == 'window' else 'Formule'} {a['act']} : « {_q(o['quote'])} »",
                 "facets": [f for f in a["facets"] if f in focus],
                 "source_kind": "édition" if o["edition"] else ("fiche " + o["source"] if o["source"] != "publication" else "étude"),
                 "evidence": [ev]}
            v = vf.verify(p).to_dict()
            (props if v["passed_all_checks"] else rejected).append({"proposition": p, "verdict": v, "act": a["act"],
                                                                    "facets": a["facets"], "fields": a["fields"]})
    # historiographie (citations vérifiées)
    hist = []
    for h in historiography(corpus, spec, spec.get("historiography", {}).get("limit", 60)):
        p = {"id": f"{tag}:H:{len(hist) + 1}", "kind": "interpretation_historiographique", "predicate": "cite",
             "statement": f"Passage de la publication : « {_q(h['quote'])} »",
             "evidence": [{"stance": "soutient", "ref_type": "publication", "ref_id": h["publication_id"],
                           "page": h["page"], "quote": h["quote"]}]}
        v = vf.verify(p).to_dict()
        if v["passed_all_checks"]:
            hist.append(h | {"verified": True})
    # formules citées dans un discours savant (hors statistiques d'actes), citations vérifiées
    sav = []
    for o in savantes:
        if not set(focus) & set(o["facets"]):
            continue
        p = {"id": f"{tag}:S:{len(sav) + 1}", "kind": "interpretation_historiographique", "predicate": "cite",
             "statement": f"Formule citée dans une étude : « {_q(o['quote'])} »", "evidence": [{"stance": "soutient", "ref_type": "publication",
             "ref_id": o["publication_id"], "page": o["page"], "quote": o["quote"]}]}
        if vf.verify(p).to_dict()["passed_all_checks"]:
            pub = corpus.pubs.get(o["publication_id"], {})
            sav.append({"publication_id": o["publication_id"], "page": o["page"], "facets": o["facets"],
                        "title": pub.get("title", "")[:160], "authors": pub.get("authors", "")[:120],
                        "year": pub.get("year"), "quote": o["quote"]})
    # tests et hypothèses
    tests = {}
    for t in spec.get("tests", []):
        fn = TESTS[t["kind"]]
        tests[t["id"]] = {"label": t["label"], "kind": t["kind"],
                          "result": fn(acts, t.get("focus", focus), *t.get("args", []))}
    hyps = []
    for h in spec.get("hypotheses", []):
        res = []
        for tid, expect in h.get("predictions", {}).items():
            r = tests.get(tid, {}).get("result", {})
            verdict = r.get("verdict", "test absent")
            if verdict.startswith("indécidable"):
                status = "indécidable"
            else:
                status = "compatible" if re.search(expect, verdict) else "non compatible"
            res.append({"test": tid, "prediction": expect, "observed": verdict, "status": status})
        st = [r["status"] for r in res]
        overall = ("non soutenue" if "non compatible" in st else
                   ("soutenue par les tests disponibles" if st and all(s == "compatible" for s in st) else
                    ("partiellement soutenue" if "compatible" in st else "indécidable")))
        hyps.append({"id": h["id"], "statement": h["statement"], "origin": h.get("origin"), "kind": "hypothese",
                     "predictions": res, "assessment": overall})
    by_facet = collections.Counter(f for a in acts.values() for f in a["facets"])
    dossier = {
        "id": spec["id"], "version": version, "created": datetime.date.today().isoformat(),
        "question": spec["question"], "scope": spec.get("scope"), "cdc_ref": spec.get("cdc_ref"),
        "engine": {"module": "karolin.engine.dossier", "git_commit": git_commit()},
        "memory": {"db": db, "db_sha256": sha256_file(Path(db)),
                   "literature_pages": corpus.con.execute("SELECT count(*) FROM literature_page").fetchone()[0]},
        "spec": spec,
        "counts": {"occurrences": len(occ_all), "attestation_occurrences": len(occ),
                   "scholarly_mentions": len(savantes), "fragments_excluded": len(fragments),
                   "fragments_excluded_with_focal_facet": sum(1 for o in fragments if set(focus) & set(o["facets"])),
                   "acts": n_acts, "acts_by_facet": dict(by_facet),
                   "attestations_by_context": dict(collections.Counter(o.get("context", "fiche") for o in occ_all if o["kind"] == "attestation")),
                   "attestations_excluded_by_context": len(ctx_excluded),
                   "units_excluded_by_relevance": sum(1 for o in occ_all if o["kind"] == "hors_pertinence"),
                   "units_excluded_by_relevance_with_focal_facet": sum(1 for o in occ_all if o["kind"] == "hors_pertinence" and set(focus) & set(o["facets"])),
                   "focal_acts": len(focal), "focal_propositions_verified": len(props),
                   "focal_propositions_rejected_by_verifier": len(rejected),
                   "historiography_passages_verified": len(hist)},
        "facts": [{"act": r["act"], "facets": r["facets"], "fields": r["fields"],
                   "evidence": r["proposition"]["evidence"][0], "kind": r["proposition"]["kind"],
                   "verifier": [c["detail"] for c in r["verdict"]["checks"] if c["code"] == "V2_quote"]} for r in props],
        "rejected": [{"act": r["act"], "evidence": r["proposition"]["evidence"][0],
                      "failed_checks": [c for c in r["verdict"]["checks"] if not c["ok"]]} for r in rejected],
        "excluded_by_context": [{"publication_id": o["publication_id"], "page": o["page"], "label": o.get("label"),
                                 "facets": o["facets"], "context": o["context"], "signals": o["context_signals"],
                                 "quote": o["quote"]} for o in ctx_excluded if set(focus) & set(o["facets"])][:200],
        "historiography": hist, "scholarly_mentions": sav, "tests": tests, "leads": leads(corpus, focal),
        "fragments_with_focal_facet": [{"publication_id": o["publication_id"], "page": o["page"], "facets": o["facets"],
                                        "quote": o["quote"]} for o in fragments if set(focus) & set(o["facets"])][:200], "hypotheses": hyps,
        "limits": spec.get("limits", []),
    }
    dossier["conclusion"] = conclude(dossier, spec)
    prev = out_dir / f"v{version - 1}.json"
    if prev.exists():
        p = json.loads(prev.read_text())
        dossier["diff_with_previous"] = {"previous_version": version - 1,
                                         "counts_before": p.get("counts"), "counts_after": dossier["counts"],
                                         "assessments_before": {h["id"]: h["assessment"] for h in p.get("hypotheses", [])},
                                         "assessments_after": {h["id"]: h["assessment"] for h in hyps}}
    return dossier


def conclude(d: dict, spec: dict) -> dict:
    """Conclusion déterministe : état des hypothèses, solidité, conditions de révision, questions
    nouvelles tirées des tests indécidables et des pistes. Aucune interprétation libre."""
    n = d["counts"]["focal_acts"]
    solid = "faible" if n < 10 else ("moyenne" if n < 30 else "forte")
    questions = []
    for tid, t in d["tests"].items():
        r = t["result"]
        if str(r.get("verdict", "")).startswith("indécidable"):
            have = r.get("n_A", r.get("n_focus", r.get("n_focus_with_field", r.get("n"))))
            questions.append(f"{tid} ({t['label']}) reste indécidable avec {have} acte(s) : réunir des attestations "
                             f"supplémentaires (éditions non encore acquises, originaux).")
    for x in d.get("leads", []):
        if 0 < x["pages"] <= 120:
            questions.append(f"Examiner les {x['pages']} pages qui mentionnent {x['name']} ({x['field']} de {x['act']}) : "
                             f"carrière, dates d'attestation, successeur.")
    return {
        "focal_acts": n, "solidity": solid,
        "hypotheses": {h["id"]: h["assessment"] for h in d["hypotheses"]},
        "statement": (f"Sur {d['counts']['acts']} clauses de recognition distinctes relevées, {n} portent une mention focale "
                      f"({', '.join(spec['focus'])}). Avec cet effectif, la solidité des conclusions est {solid} ; "
                      "aucune hypothèse n'est présentée comme établie au-delà de ce que montrent les tests ci-dessus."),
        "revision_conditions": ["Toute nouvelle attestation focale (un seul acte suffit à changer les tests à faible effectif).",
                                "L'acquisition d'éditions d'actes manquantes (voir limites) ou des originaux correspondants.",
                                "Une correction des champs extraits (souscripteur, supérieur, défunt) sur les citations jointes."],
        "new_questions": questions[:30],
    }


def to_markdown(d: dict) -> str:
    L = [f"# Dossier explicatif {d['id']} — version {d['version']} ({d['created']})", "",
         f"**Question.** {d['question']}", "", f"**Portée.** {d.get('scope') or '—'}  ", f"Référence : {d.get('cdc_ref') or '—'}", "",
         "Produit par `karolin.engine.dossier` (aucun modèle génératif). Chaque fait ci-dessous est une citation "
         "exacte vérifiée à la page par le vérificateur V1–V6 ; les hypothèses restent des hypothèses.", "",
         f"Mémoire : `{d['memory']['db_sha256'][:16]}…`, {d['memory']['literature_pages']} pages de littérature. "
         f"Moteur : `{d['engine']['git_commit'][:16]}`.", "", "## 1. Comptes", ""]
    c = d["counts"]
    L += [f"- Occurrences relevées : {c['occurrences']} ; actes distincts (regroupement des réimpressions) : {c['acts']}",
          f"- Facettes (actes) : " + ", ".join(f"{k} = {v}" for k, v in sorted(c["acts_by_facet"].items())),
          f"- Actes focaux : {c['focal_acts']} ; propositions vérifiées : {c['focal_propositions_verified']} ; "
          f"rejetées par le vérificateur : {c['focal_propositions_rejected_by_verifier']}",
          f"- Formules citées dans un discours savant (exclues des statistiques d'actes) : {c.get('scholarly_mentions', 0)}",
          f"- Contexte des attestations (`karolin.epistemic.context`) : "
          + ", ".join(f"{k} = {v}" for k, v in sorted(c.get("attestations_by_context", {}).items()))
          + f" ; exclues des statistiques : {c.get('attestations_excluded_by_context', 0)}",
          f"- Passages historiographiques vérifiés : {c['historiography_passages_verified']}",
          f"- Unités écartées par le contrôle de pertinence (objet hors question) : {c.get('units_excluded_by_relevance', 0)}"
          f" (dont avec facette focale : {c.get('units_excluded_by_relevance_with_focal_facet', 0)})", "",
          "## 2. Faits directement attestés (actes focaux)", ""]
    for f in d["facts"][:200]:
        e = f["evidence"]
        loc = (f"`{e['ref_id']}` p. {e.get('page')} (PDF)" if e["ref_type"] == "publication" else f"{e['ref_type']} `{e['ref_id']}`")
        flds = ", ".join(f"{k} = {v}" for k, v in f["fields"].items())
        ctx = f" *({e['context'].replace('_', ' ')})*" if e.get("context") else ""
        L.append(f"- **{f['act']}** [{', '.join(f['facets'])}] {loc}{ctx} — « {e['quote']} »" + (f" ({flds})" if flds else ""))
    if d.get("excluded_by_context"):
        L += ["", "### 2 bis. Passages focaux écartés par le contrôle de contexte (non comptés comme formules)", ""]
        for x in d["excluded_by_context"]:
            sig = {k: v for k, v in x["signals"].items() if v}
            L.append(f"- `{x['publication_id']}` p. {x['page']} (imprimée {x.get('label') or '?'}) — **{x['context'].replace('_', ' ')}** — "
                     f"« {x['quote']} » — indices : `{json.dumps(sig, ensure_ascii=False)[:300]}`")
    L += ["", "## 3. Tests (critères fixés dans la spécification avant calcul)", ""]
    for tid, t in d["tests"].items():
        r = t["result"]
        L.append(f"### {tid} — {t['label']}")
        L.append(f"- Critère : {r.get('criterion')}")
        L.append(f"- Verdict : **{r.get('verdict')}**")
        brief = {k: v for k, v in r.items() if k not in ("criterion", "verdict", "rows", "acts_only_in_studies")}
        L.append(f"- Données : `{json.dumps(brief, ensure_ascii=False)[:900]}`")
        if r.get("rows"):
            L.append(f"- Détail (10 premières lignes) : `{json.dumps(r['rows'][:10], ensure_ascii=False)[:1200]}`")
        L.append("")
    L += ["## 4. Hypothèses concurrentes et implications vérifiables", ""]
    for h in d["hypotheses"]:
        L.append(f"### {h['id']} — {h['assessment']}")
        L.append(f"{h['statement']}  ")
        L.append(f"*Origine : {h.get('origin')}*")
        for p in h["predictions"]:
            L.append(f"- {p['test']} : prédiction « {p['prediction']} » ; observé « {p['observed']} » → **{p['status']}**")
        L.append("")
    L += ["## 5. Historique des interprétations (passages vérifiés, ordre chronologique)", ""]
    for h in d["historiography"]:
        L.append(f"- {h['authors'] or '?'} ({h['year'] or 's.d.'}), *{h['title']}*, `{h['publication_id']}` p. {h['page']} — « {h['quote']} »")
    if d.get("scholarly_mentions"):
        L += ["", "### 5 bis. Formules focales citées dans les études (hors statistiques d'actes)", ""]
        for h in d["scholarly_mentions"]:
            L.append(f"- {h['authors'] or '?'} ({h['year'] or 's.d.'}), `{h['publication_id']}` p. {h['page']} [{', '.join(h['facets'])}] — « {h['quote']} »")
    if d.get("leads"):
        L += ["", "## 5 ter. Pistes : autres mentions des noms des actes focaux (à examiner, non probantes)", ""]
        for x in d["leads"]:
            pubs = "; ".join(f"`{p['publication_id']}` ({p['pages']} p.)" for p in x["publications"])
            L.append(f"- {x['act']} {x['field']} = {x['name']} (préfixe « {x['prefix']} ») : {x['pages']} pages — {pubs}")
    c = d.get("conclusion")
    if c:
        L += ["", "## 6. Conclusion (déterministe), solidité, questions nouvelles", "", c["statement"], "",
              "Hypothèses : " + " ; ".join(f"{k} {v}" for k, v in c["hypotheses"].items()), "", "Conditions de révision :"]
        L += [f"- {x}" for x in c["revision_conditions"]] + ["", "Questions nouvelles engendrées par l'enquête :"]
        L += [f"- {x}" for x in c["new_questions"]]
    L += ["", "## 7. Limites", ""] + [f"- {x}" for x in d.get("limits", [])]
    if d.get("rejected"):
        L += ["", "## 8. Propositions rejetées par le vérificateur", ""]
        for r in d["rejected"][:50]:
            L.append(f"- {r['act']} `{r['evidence']['ref_id']}` : " + "; ".join(c["detail"] for c in r["failed_checks"]))
    if d.get("diff_with_previous"):
        L += ["", "## 9. Évolution depuis la version précédente", "", f"`{json.dumps(d['diff_with_previous'], ensure_ascii=False)[:1500]}`"]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "research" / "dossiers"))
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    out_dir = Path(a.out) / spec["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    d = build(spec, a.db, out_dir)
    (out_dir / f"v{d['version']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
    (out_dir / f"v{d['version']}.md").write_text(to_markdown(d))
    print(json.dumps({"dossier": spec["id"], "version": d["version"], "counts": d["counts"],
                      "hypotheses": {h["id"]: h["assessment"] for h in d["hypotheses"]}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
