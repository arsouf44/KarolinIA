"""Extraction acte par acte depuis les éditions de sources en mémoire (cahier §8, continuation §5).

Le texte d'une édition est en mémoire sous forme de **pages**. Ce module le découpe en **actes**, sans
liste propre à une édition :

1. Les pages d'une édition sont concaténées, avec leurs décalages, pour retrouver la page et la
   pagination imprimée de chaque caractère.
2. L'apparat de bas de page (bloc ouvert par « (a) », « a) », « 1) »… dans la seconde moitié de la
   page) est séparé du texte et conservé à part.
3. **Début d'acte** : invocation (« In nomine… », y compris l'initiale ornée perdue « N nomine »)
   ou, à défaut, intitulation (« Karolus gratia Dei rex », « Chlodovius rex Francorum »…).
4. **Fin d'acte** : clause de date (« Data », « Datum », « Actum », « Judicatum ») suivie de
   « Amen », « feliciter » ou de la fin de la proposition de date. Un acte sans eschatocole retrouvé
   est écarté et compté comme incomplet.
5. **En-tête** : le texte entre la fin de l'acte précédent et le début de celui-ci. On y lit le
   numéro, l'analyse, la tradition et les cotes.
6. **Champs** : intitulation, lieu (« Actum … »), clause de date et recognition, chacun avec sa
   position. Aucun champ n'est déduit hors du texte.
7. **Témoins** : cotes AN de l'en-tête (« Original… K 17, n° 1 ») rattachées aux témoins Karolin.
   Le rattachement est marqué fort si la cote figure dans l'en-tête, faible si elle figure ailleurs.

Sorties :
- `data/acts/acts.jsonl` : textes des actes, non versionnés comme toute la littérature ;
- `research/acts/acts_index.jsonl` : versionné, avec identifiants, pages, numéro, cotes, liens,
  longueurs et sha256 du texte, mais sans texte ;
- un résumé.

Usage : python -m karolin.acts.extract [--db knowledge/karolin.db] [--pub ID …]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from karolin.kb.edition_links import ANY as COTE, matches as cote_matches, witnesses as an_witnesses

ROOT = Path(__file__).resolve().parents[3]
EDITION_CATS = ("ed", "édition de sources")

INVOCATION = re.compile(
    r"(?:\b[I1lJ]n|(?<![A-Za-z])N|\bIN|(?<![A-Za-z])N\s)\s*(?:nomine|NOMINE|n[o0](?:m|rn|ra)[i1l]?ne)\s+(?:sanct|domini|dei|patris|summ|"
    r"individu|christi|xpisti|salvatoris|altissimi|sancte|sancti|s\.|D\.)", re.I)
# « In Dei nomine » : seulement en début de ligne ou de phrase, avec majuscule (« … in Dei nomine obtineat
# vigorem » est la clause finale, pas une invocation)
INVOCATION2 = re.compile(r"(?:^|(?<=\n)|(?<=[.:]\s)|(?<=\)\s))\s*(?-i:In)\s+(?:Christi|Xpisti|Dei)\s+nomine\b(?!\s*,?\s*feliciter)", re.I)
# invocation dont « In nomine » est illisible à l'OCR : « … sanctae et individuae Trinitatis » en tête de ligne
INVOCATION3 = re.compile(r"(?:^|\n)[^\n]{0,40}?\b(?:sanct\w*|s\.)\s*\W{0,4}\s*et\s+individu\w*\s+trinitatis", re.I)
KINGS = (r"Chlodov\w+|Chlodoveus|Childeber\w+|Chlothar\w+|Clothar\w+|Dagober\w+|Theuderic\w+|Theoderic\w+|"
         r"Chilperic\w+|Sigiber\w+|Pippin\w*|Pipin\w*|Carlomann\w*|Karlomann\w*|Carlom\w+|Karol\w+|Carol\w+|"
         r"Hludow\w+|Ludow\w+|Ludov\w+|Hlodow\w+|Lothar\w+|Hlothar\w+|Odo|Rodulf\w+|Radulf\w+|Robert\w+|"
         r"Hugo|Philipp\w+|P\w{1,4}ipp\w+|Phil[il1]?p[uv]s|Henric\w+|Heinric\w+|Otto|Conrad\w+|Chuonrad\w+|Arnulf\w+|Zuendibold\w*|Boso|"
         r"L[uo]dov\w+|L[uo]dow\w+|"   # OCR : « Phiiippus », « Pliilippus », « Pbilippus », « LoDOviCDS »
         r"Berengar\w+|Wido|Lambert\w+")
INTITULATIO = re.compile(
    r"\b(?:" + KINGS + r")\b[\s,'\"`^*’”]{0,8}(?:\w+\s+){0,2}?(?:divina\s+(?:ordinante|propitiante|propiciante|favente|annuente|"
    r"largiente|disponente|providente)|dei\s+gra[tc]ia|gra[tc]ia\s+dei|misericordia\s+dei|dei\s+misericordia|"
    r"rex\s+francorum|propitiante\s+divina|propiciante\s+clementia|clementia\s+dei)", re.I)
SIGNUM = re.compile(r"\bs\s*ignum\w*|(?-i:\bS\.\s*[(*&A-Z])|\bmonogramm\w*|\blocus\s+sigilli|\bdata\s+per\s+manum", re.I)
CORROB = re.compile(r"\b(?:anul[io]\s+nostr\w*|annul[io]\s+nostr\w*|sigill\w+|signari|insigniri|manu\s+propria|"
                    r"propria\s+manu|impressione|bull\w*\s+nostr\w*)\b", re.I)
# clause de date, y compris les déformations d'OCR courantes (« Actiun », « AcUim », « Aclum », « Dalum »)
# Majuscule exigée (« data » minuscule est un participe dans le dispositif : « pecunia data »), sauf
# « actum » minuscule après une clause « Data » (MGH), retrouvé par la recherche du « Amen » final.
DATING = re.compile(r"(?-i:\b(?:Data|Datum|Dalum|Dafum|Actum|Aclum|Actiun|Acium|Actnm|Aetum|Acliim|Dat\.|[IJ]udicatum|Datae|"
                    r"DATA|DATUM|ACTUM)\b|\bA[ce][tlU][ui1l][umn]{1,2}\b)"
                    r"|(?<=[;,])\s*(?:actum|aclum|actnm|aetum|ai-tuni|aeltun)\b")   # « … regni xv; actum Rome » (MGH)
END = re.compile(r"\b(?:feliciter\s*[.,;:]?\s*Amen|Amen|feliciter)\b\s*[.,;:]?", re.I)   # \b : pas « testamen »
# actes capétiens : « … astantibus in palatio nostro quorum nomina supposita sunt et signa. Signum … Data vacante
# cancellaria » : la liste des signa et la date de chancellerie font partie de l'acte
CAPETIAN_TAIL = re.compile(r"(?:supposita\s+sunt\s+et\s+signa|nomina\s+supposita|astantibus\s+in\s+palatio)", re.I)
CHANCERY_DATE = re.compile(r"\bData\W{0,3}(?:\s*\d{1,2}\s*)?\s*(?:vacante|per\s+manum)[^.]{0,160}(?:\.|\bcancellaria\b)", re.I)
# souscriptions placées après la date (« Signum domni Hlotharii… Arnulfus Cancellarius … recognovit ») : on les absorbe
# si elles suivent immédiatement la fin trouvée
TAIL_LINE = re.compile(r"\s*(?:\d{1,2}\s+)?(?:(?:Signum|S\.)\s[^.\n]{0,160}\.?|[^.\n]{0,140}\b(?:recognovit|recognovi|relegi|"
                       r"subscripsit|subscripsi|notavi|notavit)\b[^.\n]{0,60}\.?)", re.I)
# numéro en chiffres romains seul sur sa ligne, suivi de la date (« XLII » puis « 977, 5 août ») : recueils de l'Académie
NUMBER_LINE = re.compile(r"(?:^|\n)\s*([IVXLC]{1,8})\s*\.?\s*\n+\s*(?:[\[(]?\s*(?:[\dgq]\d{2,3}\b|v\.|vers|avant|après|entre))", re.I)
RUNNING_HEAD_BEFORE = re.compile(r"[A-ZÀ-Ý]{4,}\s*$")      # « LOUIS IV. » : titre courant, pas un numéro
NUMBER = re.compile(r"(?:^|\n|\s{2,})(?<![nN][°o\"º])\s*([IVXLC]{1,8}|\d{1,4})\s*\.\s+(?=[A-ZÀ-Ý\[(\d])")
ROMAN = re.compile(r"(?=[MDCLXVI])M{0,3}(?:C[MD]|D?C{0,3})(?:X[CL]|L?X{0,3})(?:I[XV]|V?I{0,4})$")


def roman_to_int(r: str) -> int | None:
    r = r.upper()
    if not ROMAN.match(r):
        return None
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    n = 0
    for a, b in zip(r, r[1:] + " "):
        n += -vals[a] if b != " " and vals.get(b, 0) > vals[a] else vals[a]
    return n


def number_value(tok: str) -> int | None:
    """Valeur d'un numéro d'acte ; refuse les sigles de manuscrits (« C. », « D. ») et les années."""
    t = tok.strip().rstrip(".")
    if t.isdigit():
        v = int(t)
        return v if 0 < v < 500 else None
    if t.upper() in ("C", "D", "M", "L"):
        return None
    t = t.replace("l", "I") if t[:-1].isupper() else t           # « LXIl » (OCR)
    return roman_to_int(t)


SOURCE = re.compile(r"\b(?:Ex\s+(?:autographo|chartulario|cartulario|archivo|tabulario|schedis|MS|codice|apographo)|"
                    r"Apud\s+[A-Z]\w+|Original|Orig\.|Copie|Cartulaire|Vidimus|Charta|Bibl\.?\s+nat|Arch\.?\s+nat|"
                    r"Archives\s+nationales|Pancarte)\b", re.I)
RECOGNITION = re.compile(r"[^.;:]{0,160}\b(?:r[eé]c[o0][gq][nu][o0][vu][i1l]t?|rel[eé]g[i1l]t?|[ij]ussus\s+optulit|"
                         r"optulit|subscripsi|subscripsit)\b[^.;:]{0,60}", re.I)
PLACE = re.compile(r"\bActum\s+([^.;]{2,80})", re.I)
FOOTNOTE_LINE = re.compile(r"^\s*(?:\(\s*[a-z1-9]\s*\)|[a-z1-9]\)|\*\))\s+\S", re.M)
MAX_ACT = 28000           # caractères au plus entre le début et la fin d'un acte
MAX_TO_DATING = 12000     # au-delà, la date n'est acceptée que si aucun autre début ne s'intercale
MAX_LONG = 25000          # acte long (listes de biens, notes de l'éditeur intercalées par l'OCR)
MIN_ACT = 300


def split_apparatus(text: str) -> tuple[str, str]:
    """Sépare le bloc de notes de bas de page (s'il commence dans la seconde moitié de la page)."""
    for m in FOOTNOTE_LINE.finditer(text):
        if m.start() >= len(text) * 0.5:
            block = text[m.start():]
            if len(FOOTNOTE_LINE.findall(block)) >= 1 and len(block) < len(text) * 0.6:
                return text[:m.start()], block
            break
    return text, ""


def load_edition(con: sqlite3.Connection, pid: str):
    """Texte de l'édition (sans apparat), décalages de pages, apparat par page."""
    parts, offsets, app = [], [], {}
    pos = 0
    for page, label, text in con.execute("SELECT page, label, text FROM literature_page WHERE publication_id=? ORDER BY page",
                                         (pid,)):
        body, notes = split_apparatus(text or "")
        offsets.append((pos, page, label))
        parts.append(body)
        if notes:
            app[page] = notes
        pos += len(body) + 1
    return "\n".join(parts), offsets, app


def page_at(offsets, pos):
    lo, hi = 0, len(offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if offsets[mid][0] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return offsets[lo][1], offsets[lo][2]


def starts(text: str):
    """Débuts d'actes : invocation, ou intitulation non précédée d'une invocation proche."""
    inv = {m.start() for m in INVOCATION.finditer(text)} | {m.start() for m in INVOCATION2.finditer(text)}
    for m in INVOCATION3.finditer(text):
        if not any(0 <= m.end() - i <= 80 for i in inv):
            inv.add(m.start() + (1 if text[m.start()] == "\n" else 0))
    inv = sorted(inv)
    out = list(inv)
    for m in INTITULATIO.finditer(text):
        if not any(0 <= m.start() - i <= 250 for i in inv):
            out.append(m.start())
    return sorted(set(out))


SIGNA_ITEM = re.compile(r"(?-i:\bS\.\s*\[?\s*[A-Z][\w']+)|\b(?:Signum|Sig\.)\s+\w+|"
                        r"\b\w+\s+(?:cancellari\w*|notari\w*)\s+(?:\w+\s+){0,2}?(?:subscrip\w+|relegendo\s+\w+|recognov\w+)|"
                        r"\bdata\s+per\s+manum\s+[^.]{0,120}", re.I)


ROYAL_SIGN = re.compile(r"\bS(?:ignum|\.)?\s*\]?\s*(?:domni\s+|domini\s+)?\[?\s*(?:\w+\s*\]?\s*,?\s*)?(?:gloriosissimi\s+)?"
                        r"(?:r[eé]gis|imperatoris)\b|\bcancellari\w*\s+(?:\w+\s+){0,2}?(?:subscrip|relegendo|recognov)|"
                        r"\bdata\s+per\s+manum|\bvacante\s+\W*\w*\s*cancellari", re.I)


def extend_to_signa(text: str, end: int, limit: int, window: int = 1800) -> int:
    """Actes capétiens : après la date viennent souvent une clause pénale, puis la liste des souscriptions
    (« S. Hugonis comitis. S. … ») et la souscription du chancelier. Si un tel bloc (deux souscriptions au moins,
    ou celle du chancelier) suit à faible distance, sans nouveau début d'acte ni numéro d'édition entre les deux,
    la fin de l'acte est portée à la fin de ce bloc."""
    stop = min(limit, end + window)
    for rx in (INVOCATION, INVOCATION3, NUMBER_LINE):
        m = rx.search(text, end, stop)
        if m:
            stop = m.start()
    items = list(SIGNA_ITEM.finditer(text, end, stop))
    block = text[end:items[-1].end()] if items else ""
    # le bloc doit être celui d'un acte royal : signum du roi ou souscription du chancelier (une liste de « S. »
    # seule peut être celle d'une charte de comte, ou des « S. » = saint dans une chronique)
    if not items or not ROYAL_SIGN.search(block):
        return end
    last = items[-1]
    dot = re.compile(r"[.;]").search(text, last.end(), min(stop, last.end() + 160))
    return dot.end() if dot else last.end()


def find_end(text: str, s: int, next_start: int | None):
    """Fin de l'acte commençant en s : clause de date puis Amen/feliciter (ou fin de la proposition).
    Renvoie (début de la date, fin, « amen » | « proposition »)."""
    limit = min(len(text), s + MAX_ACT, next_start if next_start is not None else len(text))
    best = None
    for d in DATING.finditer(text, s + MIN_ACT, min(limit, s + MAX_LONG)):
        if best is not None and d.start() > s + MAX_TO_DATING:
            return best          # au-delà de la fenêtre ordinaire, une date close plus proche l'emporte
        # « Amen » d'une invocation suivante (« In nomine sancte et individue Trinitatis. Amen ») n'est pas
        # la fin de cet acte : la recherche s'arrête au prochain début
        nxt_inv = next((m.start() for m in (INVOCATION.search(text, d.end(), min(limit, d.end() + 700)),
                                             INVOCATION3.search(text, d.end(), min(limit, d.end() + 700))) if m), None)
        e = END.search(text, d.end(), min(limit, d.end() + 700, nxt_inv if nxt_inv is not None else len(text)))
        if e:
            best = (d.start(), e.end(), "amen")
            # une seconde clause de date (Data… Actum…) peut suivre : on la prend si elle est proche
            d2 = DATING.search(text, e.end(), min(limit, e.end() + 250))
            if d2:
                e2 = END.search(text, d2.end(), min(limit, d2.end() + 500, nxt_inv if nxt_inv is not None else len(text)))
                if e2:
                    best = (d.start(), e2.end(), "amen")
            return best
        if best is None:
            stop = re.compile(r"[.;](?=\s+[A-ZÀ-Ý(\d])").search(text, d.end() + 20, min(limit, d.end() + 400))
            if stop:
                end = stop.end()
                if CAPETIAN_TAIL.search(text, max(d.end(), end - 120), end):
                    cd = CHANCERY_DATE.search(text, end, min(limit, end + 900))
                    if cd:
                        end = cd.end()
                for _ in range(12):
                    m = TAIL_LINE.match(text, end)
                    if not m or m.end() - end > 260 or m.end() > limit:
                        break
                    end = m.end()
                end = extend_to_signa(text, end, limit)
                best = (d.start(), end, "proposition")
    return best


def clean(t: str) -> str:
    t = re.sub(r"\(\s*[a-z]\s*\)|(?<=\w)[a-z]\)", "", t)            # appels de notes
    t = re.sub(r"(?m)^\s*[A-ZÀ-Ý .,'’-]{8,}\s*\d*\s*$", "", t)       # titres courants en capitales
    t = re.sub(r"-\s*\n\s*", "", t)                                 # césures
    return re.sub(r"\s+", " ", t).strip()


def extract_edition(con, pid: str, title: str, cote_table) -> tuple[list[dict], dict]:
    text, offsets, app = load_edition(con, pid)
    st = starts(text)
    acts, stats = [], collections.Counter()
    prev_end = 0
    i = 0
    while i < len(st):
        s = st[i]
        if s < prev_end:
            i += 1
            continue
        nxt = next((x for x in st[i + 1:] if x > s + MIN_ACT), None)
        fe = find_end(text, s, None)
        if not fe:
            stats["début sans eschatocole retrouvé"] += 1
            i += 1
            continue
        d0, e, how = fe
        raw0 = text[s:e]
        # validité : un acte a un protocole fort (invocation ou intitulation) ET un eschatocole
        # (date close par Amen/feliciter, ou date accompagnée d'un signum, d'une recognition ou d'une
        # corroboration) ; sinon c'est un récit, une table ou un fragment
        has_inv = bool(INVOCATION.match(text, s) or INVOCATION2.match(text, s) or INVOCATION.search(raw0[:40])
                       or INVOCATION2.search(raw0[:40]))
        has_int = bool(INTITULATIO.search(raw0[:700]))
        esch = how == "amen" or bool(SIGNUM.search(raw0[max(0, d0 - s - 1500):]) or RECOGNITION.search(raw0[max(0, d0 - s - 900):])
                                     or CORROB.search(raw0[max(0, d0 - s - 1500):]))
        if not ((has_inv or has_int) and esch):
            stats["début rejeté (protocole ou eschatocole insuffisant)"] += 1
            i += 1
            continue
        if nxt is not None and nxt < d0:
            # un autre début avant la date : acte imbriqué (insertion, vidimus) ou faux début ;
            # on garde l'ensemble si l'écart est court, sinon on passe au début suivant
            if d0 - s > MAX_TO_DATING:
                stats["début abandonné (date trop lointaine)"] += 1
                i += 1
                continue
            stats["acte contenant un autre début (insertion probable)"] += 1
        elif d0 - s > MAX_TO_DATING:
            stats["acte long (aucun autre début avant la date)"] += 1
        header_full = text[prev_end:s][-6000:]
        header = header_full[-1500:]
        raw = text[s:e]
        p0, l0 = page_at(offsets, s)
        p1, l1 = page_at(offsets, e)
        nums = []
        for rx in (NUMBER_LINE, NUMBER):
            for m in rx.finditer(header_full):
                if RUNNING_HEAD_BEFORE.search(header_full[max(0, m.start(1) - 20):m.start(1)]):
                    continue
                v = number_value(m.group(1))
                if v is not None:
                    nums.append((m.group(1), v))
            if nums:
                break
        cotes, wits = [], []
        for zone, z in (("en-tête", header), ("texte", raw)):
            for m in COTE.finditer(z):
                cotes.append({"cote": m.group(0), "zone": zone})
                for w, amb in cote_matches(m, cote_table):
                    wits.append({"witness_id": w[0], "shelfmark": w[1], "zone": zone, "ambiguous": amb,
                                 "strength": "forte" if zone == "en-tête" and not amb else "faible"})
        intit = INTITULATIO.search(raw[:600])
        place = PLACE.search(raw)
        rec = RECOGNITION.search(raw[max(0, d0 - s - 900):])
        ctext = clean(raw)
        aid = f"act:{hashlib.sha1((pid + ':' + str(s)).encode()).hexdigest()[:12]}"
        acts.append({
            "id": aid, "publication_id": pid, "publication_title": title[:160], "seq": len(acts) + 1,
            "number": nums[0][0] if nums else None, "number_value": nums[0][1] if nums else None,
            "number_candidates": [v for _, v in nums[:6]], "end_by": how, "has_invocation": has_inv, "page_start": p0, "label_start": l0, "page_end": p1, "label_end": l1,
            "char_start": s, "char_end": e, "header": clean(header[-700:]),
            "header_raw": header_full[-3000:],          # en-tête brut (lignes conservées) : date de l'éditeur, tradition
            "source_note": bool(SOURCE.search(header[-700:])),
            "intitulatio": clean(raw[intit.start():intit.end() + 80]) if intit else None,
            "place": clean(place.group(1))[:80] if place else None,
            "dating": clean(text[d0:e])[:400],
            "recognition": clean(rec.group(0))[:300] if rec else None,
            "cotes": cotes, "witness_links": wits,
            "apparatus": clean(" ".join(app.get(p, "") for p in range(p0, p1 + 1)))[:4000],
            "text": ctext, "chars": len(ctext), "sha256": hashlib.sha256(ctext.encode()).hexdigest(),
            "quality": quality(ctext, how, has_inv, has_int),
        })
        stats["actes"] += 1
        prev_end = e
        i += 1
    check_sequence(acts, stats)
    return acts, dict(stats)


MODERN_WORD = re.compile(
    r"\b(?:le|la|les|des|du|une|est|sont|avec|dans|pour|par|qui|cette|acte|actes|au|aux|il|ils|été|"
    r"der|die|das|und|ist|sind|mit|von|einer|urkunde|den|dem|ein|eine|im|auf|nicht|auch|sich|wird|the|and|of|which)\b", re.I)


def quality(t: str, how: str, has_inv: bool, has_int: bool) -> dict:
    """Indicateurs de qualité, publiés : part de mots de langue moderne (notes de l'éditeur mêlées au
    texte par l'OCR), mode de fin, protocole retrouvé."""
    words = re.findall(r"\w+", t)
    ratio = len(MODERN_WORD.findall(t)) / max(1, len(words))
    flags = []
    if ratio > 0.06:
        flags.append("texte mêlé de commentaire (OCR ou mise en page)")
    if how != "amen":
        flags.append("fin sur la proposition de date")
    if not has_inv:
        flags.append("sans invocation (début sur l'intitulation)")
    return {"modern_ratio": round(ratio, 3), "flags": flags}


def check_sequence(acts: list[dict], stats) -> None:
    """Contrôle de séquence des numéros, sans rien inventer.

    Le premier numéro lu dans l'en-tête est le candidat principal. Les éditions sont découpées en
    segments (un recueil peut recommencer à 1 pour un nouveau souverain). Dans chaque segment, la
    plus longue sous-suite croissante (sauts de 25 au plus) donne les numéros « séquence ». Un acte
    hors de cette suite reçoit un autre candidat de son en-tête s'il tient entre ses voisins
    (« corrigé »), sinon il garde son numéro marqué « hors séquence ». Sans candidat, pas de numéro.
    """
    seg, segs = [], []
    for a in acts:
        v = a.get("number_value")
        if v == 1 and seg and any((x.get("number_value") or 0) > 10 for x in seg[-5:]):
            segs.append(seg)
            seg = []
        seg.append(a)
    if seg:
        segs.append(seg)
    for seg in segs:
        idx = [i for i, a in enumerate(seg) if a.get("number_value") is not None]
        best, prev = {}, {}
        for k, i in enumerate(idx):
            v = seg[i]["number_value"]
            best[i], prev[i] = 1, None
            for j in idx[:k]:
                w = seg[j]["number_value"]
                if w < v <= w + 25 and best[j] + 1 > best[i]:
                    best[i], prev[i] = best[j] + 1, j
        chain = set()
        if best:
            i = max(best, key=lambda x: (best[x], -x))
            while i is not None:
                chain.add(i)
                i = prev[i]
        for i, a in enumerate(seg):
            if i in chain:
                a["number_check"] = "séquence"
                continue
            lo = max((seg[j]["number_value"] for j in chain if j < i), default=0)
            hi = min((seg[j]["number_value"] for j in chain if j > i), default=10 ** 6)
            alt = next((v for v in (a.get("number_candidates") or []) if lo < v < hi and v <= lo + 25), None)
            if alt is not None:
                a["number_value"], a["number_check"] = alt, "corrigé (autre candidat de l'en-tête)"
                stats["numéro corrigé par un autre candidat de l'en-tête"] += 1
            elif a.get("number_value") is not None:
                a["number_check"] = "hors séquence"
                stats["numéro hors séquence"] += 1
            else:
                a["number_check"] = None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--pub", nargs="*", help="identifiants de publications (par défaut : toutes les éditions)")
    ap.add_argument("--out", default=str(ROOT / "data" / "acts" / "acts.jsonl"))
    ap.add_argument("--index", default=str(ROOT / "research" / "acts" / "acts_index.jsonl"))
    a = ap.parse_args(argv)
    con = sqlite3.connect(a.db)
    table = collections.defaultdict(list)
    for w in an_witnesses(con):
        table[(w[2], w[3], w[4])].append(w)
    if a.pub:
        pubs = [(p, (con.execute("SELECT title FROM publication WHERE id=?", (p,)).fetchone() or [""])[0] or "") for p in a.pub]
    else:
        pubs = [(r[0], r[1] or "") for r in con.execute(
            f"SELECT DISTINCT p.id, p.title FROM publication p JOIN literature_page l ON l.publication_id=p.id "
            f"WHERE p.category IN ({','.join('?' * len(EDITION_CATS))})", EDITION_CATS)]
    out, idx = Path(a.out), Path(a.index)
    out.parent.mkdir(parents=True, exist_ok=True)
    idx.parent.mkdir(parents=True, exist_ok=True)
    summary = {"editions": 0, "acts": 0, "acts_with_witness_link": 0, "strong_links": 0, "by_edition": {}, "stats": collections.Counter()}
    linked_w = set()
    with out.open("w", encoding="utf-8") as fo, idx.open("w", encoding="utf-8") as fi:
        for pid, title in pubs:
            acts, st = extract_edition(con, pid, title, table)
            summary["editions"] += 1
            summary["acts"] += len(acts)
            summary["stats"].update(st)
            nums = [x["number"] for x in acts if x["number"]]
            summary["by_edition"][pid] = {"title": title[:90], "acts": len(acts), "with_number": len(nums),
                                          "with_recognition": sum(1 for x in acts if x["recognition"]),
                                          "with_witness_link": sum(1 for x in acts if x["witness_links"]), **st}
            for x in acts:
                fo.write(json.dumps(x, ensure_ascii=False) + "\n")
                fi.write(json.dumps({k: v for k, v in x.items() if k not in ("text", "apparatus", "header", "header_raw", "dating",
                                                                          "recognition", "intitulatio", "place")}
                                    | {"has_recognition": bool(x["recognition"]), "has_place": bool(x["place"])},
                                    ensure_ascii=False) + "\n")
                if x["witness_links"]:
                    summary["acts_with_witness_link"] += 1
                for w in x["witness_links"]:
                    if w["strength"] == "forte":
                        summary["strong_links"] += 1
                        linked_w.add(w["witness_id"])
    summary["witnesses_with_strong_link"] = len(linked_w)
    summary["stats"] = dict(summary["stats"])
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
