"""Segmentation diplomatique d'un acte extrait en parties du discours (continuation §5).

Parties reconnues, dans l'ordre canonique du diplôme : invocation, intitulation, adresse et salut,
préambule (arenga), notification, exposé, dispositif, clauses finales et corroboration, souscriptions
(signa), recognition, date de temps, date de lieu (Actum), apprécation (« in Dei nomine feliciter Amen »).

La méthode est déterministe. Chaque partie est repérée par une formule-signal publiée avec elle :
« Notum sit », « Noverint » pour la notification ; « Quapropter », « concedimus », « jubemus » pour
le dispositif ; « manu propria », « anuli nostri impressione », « sigilli nostri » pour la
corroboration. Une partie dont le signal manque est déclarée absente, rien n'est deviné. Les
préambules et exposés sont repérés **par position**, entre deux signaux. Ils sont marqués comme tels,
car cette délimitation n'est pas une lecture.

Usage : ``segment(text) -> list[{"part", "start", "end", "cue", "by"}]`` ;
``python -m karolin.acts.formulae`` écrit les fréquences par édition dans
research/acts/formulae_stats.json.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

from karolin.acts.extract import CORROB, DATING, INTITULATIO, INVOCATION, INVOCATION2, INVOCATION3, RECOGNITION

ROOT = Path(__file__).resolve().parents[3]
INVOC_END = re.compile(r"(?:trinitatis|christi|aeterni|eterni|dei|domini|salvatoris)\w*\s*[.,]?\s*(?:amen\s*[.,]?)?", re.I)
TITLE_END = re.compile(r"\b(?:rex|imperator|augustus|regum\s+rex|vir\s+inluster|vir\s+illuster|francorum|"
                       r"romanorum|longobardorum|tenens)\b[^.;]{0,80}?[.;]", re.I)
# intitulation tolérante à l'OCR (« Hludowicus divina I ordinante ») : nom royal suivi d'un titre proche
from karolin.acts.extract import KINGS  # noqa: E402
TITLE_LOOSE = re.compile(r"\b(?:" + KINGS + r")\b[^.;]{0,60}?\b(?:ordinante|propitiante|propiciante|favente|annuente|"
                         r"largiente|gratia|misericordia|clementia|rex|imperator|augustus)\b", re.I)
ADDRESS = re.compile(r"\b(?:omnibus|universis|cunctis|dilectis|fidelibus)\b[^.]{0,200}?\bsalutem\b[^.]{0,40}\.", re.I)
NOTIFICATIO = re.compile(r"\b(?:notum\s+(?:sit|fieri|esse|facimus)|noverint|noverit|cognoscat|comperiat|"
                         r"sciant|sciat|compertum\s+(?:sit|esse)|pateat|innotescat|cognitum\s+sit)\b", re.I)
DISPOSITIO = re.compile(r"\b(?:quapropter|quamobrem|propterea|idcirco|unde|ideoque|proinde|"
                        r"conced\w*|concessimus|largimur|donamus|donavimus|tradimus|confirmam\w*|iubemus|jubemus|"
                        r"praecipi\w*|precipi\w*|decernimus|statuimus|sancimus|restituimus|reddimus)\b", re.I)
SANCTIO = re.compile(r"\b(?:si\s+quis\s+(?:vero|autem)|quod\s+si\s+quis|"
                     r"(?:et|ut)\s+(?:haec|hec)\s+(?:auctoritas|praeceptio|preceptio|nostra)|quod\s+ut\s+|"
                     r"ut\s+(?:autem\s+)?(?:haec|hec|hoc)\b[^.]{0,80}firm)", re.I)
SIGNUM = re.compile(r"\b(?:Signum|S\.)\s+[^.]{0,120}\.", re.I)
ACTUM = re.compile(r"\b(?:Actum|Aclum|Actiun|Acium|Actnm|Aetum)\b|(?<=[;,])\s*actum\b", re.I)
APPRECATIO = re.compile(r"(?:in\s+(?:dei|christi|domino)\s+nomine\s+)?\b(?:feliciter\s*[.,;]?\s*amen|feliciter|amen)\b\s*[.,;]?\s*$",
                        re.I)


def segment(text: str) -> list[dict]:
    """Parties diplomatiques de ``text`` (texte nettoyé d'un acte), avec positions et signal."""
    parts: list[dict] = []
    n = len(text)
    pos = 0

    def add(part, s, e, cue, by="signal"):
        if e > s:
            parts.append({"part": part, "start": s, "end": e, "cue": cue[:60], "by": by})

    m = INVOCATION.match(text) or INVOCATION2.match(text) or INVOCATION3.match(text)
    t = INTITULATIO.search(text, 0, 450) or TITLE_LOOSE.search(text, 0, 450)
    if m or re.match(r"\s*(?:I?N|In)\s*nomine", text):
        if t and t.start() < 260:
            end = t.start()                                   # l'invocation s'arrête au nom du souverain
        else:
            ends = [e.end() for e in INVOC_END.finditer(text, 0, 220)]
            end = ends[-1] if ends else min(n, 120)
        add("invocation", 0, end, text[:end])
        pos = end
    if t and t.start() >= pos - 1 and t.start() < pos + 400:
        te = TITLE_END.search(text, max(t.start(), t.end() - 20), t.end() + 300)
        end = te.end() if te else t.end()
        add("intitulation", t.start(), end, t.group(0))
        pos = end
    a = ADDRESS.match(text, pos) or ADDRESS.search(text, pos, pos + 250)
    if a and a.start() - pos < 250:
        add("adresse_et_salut", a.start(), a.end(), a.group(0))
        pos = a.end()
    # eschatocole : date de temps, date de lieu, recognition, signa (repérés depuis la fin)
    tail_from = max(pos, n - 1500)
    dat = None
    for d in DATING.finditer(text, tail_from):
        if d.group(0).strip().lower().startswith("dat"):
            dat = d
            break
    act = None
    for m in ACTUM.finditer(text, dat.start() if dat else tail_from):
        act = m
        break
    appr = APPRECATIO.search(text, max(pos, n - 80))
    esch_start = min(x.start() for x in (dat, act) if x) if (dat or act) else n
    sig = [m for m in SIGNUM.finditer(text, tail_from, esch_start + 1)]
    rec = None
    for m in RECOGNITION.finditer(text, tail_from):
        if m.start() < (esch_start + 400):
            rec = m
    first_esch = min([x.start() for x in sig] + ([rec.start()] if rec else []) + [esch_start])
    # corps : notification, préambule, exposé, dispositif, clauses finales
    body_end = first_esch
    nt = NOTIFICATIO.search(text, pos, body_end)
    co = None
    for m in CORROB.finditer(text, pos, body_end):
        co = m
        break
    sa = SANCTIO.search(text, pos, body_end)
    clause_start = min(x.start() for x in (co, sa) if x) if (co or sa) else body_end
    if nt and nt.start() < clause_start:
        if nt.start() - pos > 40:
            add("preambule", pos, nt.start(), "(entre intitulation et notification)", by="position")
        sent_end = text.find(".", nt.end())
        nend = min(sent_end + 1 if sent_end != -1 else clause_start, clause_start)
        ds = DISPOSITIO.search(text, nt.end(), clause_start)
        if ds and ds.start() > nend + 40:
            add("notification", nt.start(), nend, nt.group(0))
            add("expose", nend, ds.start(), "(entre notification et dispositif)", by="position")
            add("dispositif", ds.start(), clause_start, ds.group(0))
        else:
            add("notification_et_dispositif", nt.start(), clause_start, nt.group(0))
    else:
        ds = DISPOSITIO.search(text, pos, clause_start)
        if ds:
            if ds.start() - pos > 40:
                add("preambule_ou_expose", pos, ds.start(), "(avant le premier verbe dispositif)", by="position")
            add("dispositif", ds.start(), clause_start, ds.group(0))
        elif clause_start > pos:
            add("corps_non_segmente", pos, clause_start, "(aucun signal)", by="position")
    if clause_start < body_end:
        add("clauses_finales_et_corroboration", clause_start, body_end, (co or sa).group(0))
    for m in sig:
        add("souscription", m.start(), m.end(), m.group(0))
    if rec:
        add("recognition", rec.start(), rec.end(), rec.group(0))
    if dat:
        add("date_de_temps", dat.start(), (act.start() if act and act.start() > dat.start() else
                                             (appr.start() if appr else n)), dat.group(0))
    if act:
        add("date_de_lieu", act.start(), appr.start() if appr and appr.start() > act.start() else n, act.group(0))
    if appr and appr.start() >= esch_start:
        add("apprecation", appr.start(), n, appr.group(0))
    parts.sort(key=lambda p: p["start"])
    return parts


def main(argv=None) -> None:
    path = Path(argv[0]) if argv else ROOT / "data" / "acts" / "acts.jsonl"
    by_ed = collections.defaultdict(collections.Counter)
    n_ed = collections.Counter()
    for line in path.open(encoding="utf-8"):
        a = json.loads(line)
        ed = a["publication_title"][:70]
        n_ed[ed] += 1
        for p in {p["part"] for p in segment(a["text"])}:
            by_ed[ed][p] += 1
    out = {ed: {"acts": n_ed[ed], "part_rates": {k: round(v / n_ed[ed], 3) for k, v in sorted(c.items())}}
           for ed, c in sorted(by_ed.items(), key=lambda x: -n_ed[x[0]])}
    total = collections.Counter()
    for c in by_ed.values():
        total.update(c)
    N = sum(n_ed.values())
    res = {"acts": N, "part_rates_all": {k: round(v / N, 3) for k, v in total.most_common()}, "by_edition": out,
           "method": "signaux formulaires déterministes (karolin.acts.formulae) ; préambule et exposé délimités par position"}
    dst = ROOT / "research" / "acts" / "formulae_stats.json"
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["part_rates_all"], ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
