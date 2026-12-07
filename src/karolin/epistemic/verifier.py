"""Vérificateur déterministe des propositions et dossiers (cahier §19).

Ne repose sur AUCUN modèle génératif. Contrôles :
  V1 existence : chaque référence (témoin, image, région, publication, type de sceau,
     expérience) existe dans la mémoire exacte ;
  V2 citation exacte : toute citation (`quote`) se retrouve mot pour mot (après normalisation
     Unicode NFKC, des apostrophes, des césures de fin de ligne et des espaces) dans le texte
     source référencé ; pour une publication, dans son texte intégral acquis (page indiquée par
     `page` si fournie) — sinon le contrôle échoue en disant que le texte n'a pas été acquis ;
  V3 cohérence chronologique : une date proposée pour un acte tombe dans le règne du souverain
     auteur quand celui-ci est connu ; l'année est plausible (400–1500) ;
  V4 coordonnées : une région est contenue dans les dimensions du master de son image ;
  V5 statut : seule une proposition dont toutes les preuves passent V1–V4, qui possède au moins
     une preuve « soutient », et dont le type n'est ni hypothèse ni reconstruction peut être
     présentée comme « validée » ; les hypothèses restent étiquetées comme telles ;
  V6 indépendance : les preuves partageant un même `independence_group` comptent pour une seule ; un
     fait documenté exige au moins deux sources indépendantes (une seule pour les autres types) ;
  V7 liaison énoncé–preuve : ce que la preuve cite doit porter ce que l'énoncé affirme.
     - proposition structurée (champ d'une notice de témoin) : la valeur affirmée doit être exactement
       le contenu de ce champ dans la mémoire, et figurer dans l'énoncé ;
     - énoncé libre : citation d'au moins 4 mots ; chaque ancre de l'énoncé (nom propre, numéro de
       règne, année, nombre, identifiant) doit se retrouver dans les citations ou dans l'identité des
       références citées ; au moins 60 % des mots de contenu de l'énoncé doivent y être portés ; un énoncé
       négatif exige une citation négative ;
  V8 type contrôlé : le type épistémique n'est plus seulement déclaré. Un fait documenté exige une source
     primaire (témoin, acte d'édition) ou une édition ; une observation directe exige une région ; un
     résultat expérimental, un journal d'expérience ; une interprétation historiographique, une
     publication ; un marqueur modal (« peut-être », « probablement »…) impose le type hypothèse.
Chaque contrôle renvoie un verdict explicite et motivé ; aucune réparation silencieuse. Le contrôle
d'implication appris (cahier C3) viendra en second étage ; il n'affaiblit jamais celui-ci.
"""
from __future__ import annotations

import collections
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field

REF_TABLES = {
    "witness": ("witness", "id"), "image": ("image", "id"), "region": ("region", "id"),
    "publication": ("publication", "id"), "seal_type": ("seal_type", "id"),
    "sovereign": ("sovereign", "id"), "proposition": ("proposition", "id"),
    "edition_act": ("edition_act", "id"),
}
TEXT_FIELDS = {
    "witness": ["title", "analysis", "notes", "commentary", "bibliography", "tradition", "raw_json"],
    "image": ["caption", "transcription", "translation_note"],
    "seal_type": ["description", "legend", "note", "form_dim", "type"],
    "publication": ["title", "authors", "raw_json"],
    "sovereign": ["bio", "name", "reign"],
    "edition_act": ["header", "intitulatio", "place", "dating", "recognition", "text", "apparatus"],
}
# champs de notice vérifiables par égalité (V7 structuré)
NOTICE_FIELDS = {"date_text", "place", "act_type_label", "tradition", "support", "seal_status", "monogram",
                 "shelfmark", "beneficiary", "sovereign"}
EDITION_CATEGORIES = {"ed", "édition de sources"}
MIN_GROUPS = {"fait_documente": 2}
MIN_QUOTE_WORDS = 4
COVERAGE_MIN = 0.6
MODAL = re.compile(r"\b(peut[- ]etre|probablement|vraisemblablement|sans doute|il (?:semble|se peut|est possible)|"
                   r"pourrai(?:t|ent)|possiblement|eventuellement|plausible(?:ment)?|semble(?:nt)?|presum\w*|"
                   r"conjectur\w*|hypoth\w*|perhaps|probably|possibly|vielleicht|wahrscheinlich)\b")
NEG_STATEMENT = re.compile(r"\bn(?:e\b|')\s*\S+(?:\s+\S+){0,3}?\s+(?:pas|plus|jamais|point|guere|aucun\w*|nul\w*|rien)\b"
                           r"|\b(?:jamais|aucun|aucune|sans|non|nullement)\b")
META_NEG = re.compile(r"\b(?:il n'est pas (?:vrai|exact)|il est (?:faux|inexact)|contrairement a|a tort)\b")
NEG_QUOTE = re.compile(NEG_STATEMENT.pattern + r"|\b(?:nec|neque|nullus|nulla|nullum|nihil|numquam|nunquam|nicht|kein\w*|"
                       r"not|never|no)\b")
STOP = set("""le la les un une des du de d l au aux et ou en dans sur sous par pour avec sans que qui quoi dont ce cet cette ces
son sa ses leur leurs il elle ils elles on nous vous se est sont fut furent etait etaient ete etre avoir a ont avait
avaient plus moins tres aussi comme mais donc or ni car si ne pas tout toute tous toutes meme autre autres entre vers
selon chez lors apres avant depuis pendant ainsi alors encore deja cela celui celle ceux celles dit dits dite dites
passage passages formule formules notice temoin texte page citation cite citee etude etudes question acte actes
et in ad cum ab ex de per pro sub super quod qui quae quam est sunt atque ac vel the of and to in on for with from""".split())
STOP_CAP = {"le", "la", "les", "un", "une", "des", "du", "de", "dans", "selon", "ce", "cette", "ces", "il", "elle", "en",
            "au", "aux", "sur", "par", "pour", "passage", "formule", "notice", "date", "lieu", "type", "tradition", "support",
            "sceau", "monogramme", "cote", "souverain", "temoin", "l", "d", "a", "si", "mais", "or", "et", "ou"}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c))


NEG_LEX = ("pas", "plus", "jamais", "point", "guere", "aucun", "aucune", "nul", "nulle", "rien", "sans", "non", "ni",
           "nullement")


def neg_lexemes(text: str) -> set:
    """Mots de négation d'un énoncé négatif (forme repliée), pour exiger la même négation dans la preuve."""
    f = fold(text)
    if not NEG_STATEMENT.search(f):
        return set()
    return {w for w in re.findall(r"[a-z]+", f) if w in NEG_LEX}


def anchors(statement: str) -> list[str]:
    """Ancres de l'énoncé : noms propres (avec leur numéro de règne), années et nombres, identifiants.
    Les élisions sont retirées (« l'Aveugle » → « Aveugle ») ; tout nombre de l'énoncé est une ancre."""
    statement = unicodedata.normalize("NFC", statement or "")
    toks = re.findall(r"[\w’'.:-]+", statement)
    out = [n for n in re.findall(r"\d+", statement)]
    for i, t in enumerate(toks):
        t0 = re.sub(r"^(?:[lLdDjJmMnNsStTcC]|[qQ]u)['’]", "", t.strip(".:’'-")).strip(".:’'-")
        if not t0:
            continue
        if re.fullmatch(r"[\d.:-]+", t0):
            continue                                                          # nombres : déjà pris ci-dessus
        elif re.search(r"\d", t0) and re.search(r"[A-Za-z]", t0):           # identifiant (K-1-7-2, act:47d5…)
            out.append(t0)
        elif re.fullmatch(r"[IVXL]{1,6}", t0) and i > 0 and toks[i - 1][:1].isupper():
            out.append(t0)                                                    # numéro de règne : « Louis VII »
        elif t0[:1].isupper() and len(t0) >= 3 and fold(t0) not in STOP_CAP:
            out.append(t0)                                                    # y compris en tête de phrase
    return out


def content_words(statement: str, skip: set) -> list[str]:
    statement = unicodedata.normalize("NFC", statement or "")
    return [w for w in re.findall(r"[a-z]{4,}", fold(statement)) if w not in STOP and w not in skip]
NON_VALIDATABLE_KINDS = {"hypothese", "reconstruction", "inconnu"}


_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"',
                         "\u00ab": '"', "\u00bb": '"', "\u00ad": None, "\u2010": "-", "\u2011": "-"})


def norm(s: str, dehyphenate: bool = False) -> str:
    """Normalisation pour la comparaison de citations. Une césure de fin de ligne (PDF) est soit
    une coupure de mot (`dehyphenate=True` : « diplo-⏎matique » → « diplomatique »), soit un vrai
    trait d'union (« lui-⏎même » → « lui-même ») : les deux lectures sont essayées."""
    s = unicodedata.normalize("NFKC", s or "").translate(_QUOTES)
    s = re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2" if dehyphenate else r"\1-\2", s)
    s = re.sub(r'"\s*', '"', re.sub(r'\s*"', '"', s))          # espaces typographiques autour des guillemets
    return re.sub(r"\s+", " ", s).strip().lower()


@dataclass
class Check:
    code: str
    ok: bool
    detail: str


@dataclass
class Verdict:
    proposition: dict
    checks: list = field(default_factory=list)

    @property
    def passed(self):
        return all(c.ok for c in self.checks)

    @property
    def validated(self):
        kind = self.proposition.get("kind")
        has_support = any(c.code == "V5_support" and c.ok for c in self.checks)
        return self.passed and has_support and kind not in NON_VALIDATABLE_KINDS

    def to_dict(self):
        return {"proposition_id": self.proposition.get("id"), "statement": self.proposition.get("statement"),
                "kind": self.proposition.get("kind"), "passed_all_checks": self.passed,
                "may_be_presented_as_validated": self.validated,
                "label": ("validé" if self.validated else
                          ("hypothèse (non validable par nature)" if self.proposition.get("kind") in NON_VALIDATABLE_KINDS
                           else "non validé")),
                "checks": [c.__dict__ for c in self.checks]}


class Verifier:
    def __init__(self, db_path: str):
        self.con = sqlite3.connect(db_path)
        self.con.row_factory = sqlite3.Row

    # -- primitives
    def exists(self, ref_type: str, ref_id: str) -> bool:
        if ref_type == "experiment":
            return bool(re.fullmatch(r"[A-Za-z0-9_.:/-]+", ref_id or ""))  # renvoi à un journal versionné
        if ref_type not in REF_TABLES:
            return False
        t, k = REF_TABLES[ref_type]
        return self.con.execute(f"SELECT 1 FROM {t} WHERE {k}=?", (ref_id,)).fetchone() is not None

    def source_text(self, ref_type: str, ref_id: str) -> str:
        cols = TEXT_FIELDS.get(ref_type)
        if not cols:
            return ""
        t, k = REF_TABLES[ref_type]
        row = self.con.execute(f"SELECT {','.join(cols)} FROM {t} WHERE {k}=?", (ref_id,)).fetchone()
        return " ".join(str(row[c]) for c in cols if row and row[c]) if row else ""

    def check_quote(self, rt: str, rid: str, quote: str, page=None) -> "Check":
        q = norm(quote)
        if not q:
            return Check("V2_quote", False, "citation vide")
        if rt == "publication":
            rows = self.con.execute("SELECT page, text FROM literature_page WHERE publication_id=? ORDER BY page",
                                    (rid,)).fetchall()
            if not rows:
                meta = norm(self.source_text(rt, rid))
                if q in meta:
                    return Check("V2_quote", True, f"citation retrouvée dans la notice bibliographique {rid}")
                return Check("V2_quote", False, f"texte intégral de {rid} NON ACQUIS : citation invérifiable")
            # recherche page par page, puis à cheval sur deux pages consécutives
            def found(t):
                return q in norm(t) or q in norm(t, dehyphenate=True)
            if page is not None:
                # page indiquée d'abord : si la citation y figure entière, même verdict sans tout relire ;
                # sinon (absente ou à cheval sur deux pages), recherche complète ci-dessous
                p0 = int(page)
                if any(r["page"] == p0 and found(r["text"]) for r in rows):
                    return Check("V2_quote", True, f"citation retrouvée p. {page} (PDF) de {rid}")
            hits = [r["page"] for r in rows if found(r["text"])]
            if not hits:
                for a, b in zip(rows, rows[1:]):
                    if found(a["text"] + "\n" + b["text"]):
                        hits.append(a["page"])
            if page is not None:
                ok = int(page) in hits
                where = f"p. {page} (PDF)"
                return Check("V2_quote", ok, f"citation {'retrouvée' if ok else 'ABSENTE'} {where} de {rid}"
                             + ("" if ok or not hits else f" ; présente p. {', '.join(map(str, hits))}"))
            return Check("V2_quote", bool(hits), f"citation {'retrouvée p. ' + ', '.join(map(str, hits)) + ' (PDF)' if hits else 'ABSENTE du texte intégral'} de {rid}")
        src = norm(self.source_text(rt, rid))
        return Check("V2_quote", q in src, f"citation {'retrouvée' if q in src else 'ABSENTE'} dans {rt}:{rid}")

    def reign_bounds(self, sovereign_id: str):
        row = self.con.execute("SELECT reign FROM sovereign WHERE id=?", (sovereign_id,)).fetchone()
        if not row or not row["reign"]:
            return None
        yrs = [int(y) for y in re.findall(r"\d{3,4}", row["reign"])]
        return (min(yrs), max(yrs)) if yrs else None

    # -- vérification d'une proposition structurée
    def verify(self, prop: dict) -> Verdict:
        v = Verdict(prop)
        ev = prop.get("evidence") or []
        if not prop.get("statement"):
            v.checks.append(Check("V0_statement", False, "énoncé vide"))
        if prop.get("kind") not in ("observation_directe", "information_editoriale", "information_archivistique",
                                    "resultat_experimental", "fait_documente", "interpretation_historiographique",
                                    "inference", "hypothese", "reconstruction", "inconnu"):
            v.checks.append(Check("V0_kind", False, f"type épistémique inconnu : {prop.get('kind')!r}"))
        supports = [e for e in ev if e.get("stance") == "soutient"]
        v.checks.append(Check("V5_support", bool(supports),
                              f"{len(supports)} preuve(s) favorable(s)" if supports else "aucune preuve favorable"))
        groups = {e.get("independence_group") or f"{e['ref_type']}:{e['ref_id']}" for e in supports}
        need = MIN_GROUPS.get(prop.get("kind"), 1)
        v.checks.append(Check("V6_independence", len(groups) >= need,
                              f"{len(groups)} source(s) indépendante(s) parmi {len(supports)} preuve(s) favorable(s) ; "
                              f"exigé pour « {prop.get('kind')} » : {need}"))
        if prop.get("kind") not in NON_VALIDATABLE_KINDS:
            v.checks.append(self.check_binding(prop, supports))
        v.checks.extend(self.check_kind(prop, supports))
        for e in ev:
            rt, rid = e.get("ref_type"), e.get("ref_id")
            ok = self.exists(rt, rid)
            v.checks.append(Check("V1_exists", ok, f"{rt}:{rid} {'existe' if ok else 'INTROUVABLE'}"))
            if ok and e.get("quote"):
                v.checks.append(self.check_quote(rt, rid, e["quote"], e.get("page")))
            if ok and rt == "region":
                r = self.con.execute("""SELECT r.x0,r.y0,r.x1,r.y1,i.width,i.height FROM region r
                                        JOIN image i ON i.id=r.image_id WHERE r.id=?""", (rid,)).fetchone()
                inside = r and 0 <= r["x0"] < r["x1"] <= (r["width"] or 1e9) and 0 <= r["y0"] < r["y1"] <= (r["height"] or 1e9)
                v.checks.append(Check("V4_region", bool(inside), f"région {rid} {'dans' if inside else 'HORS de'} l'image"))
        # V3 : chronologie (si la proposition porte une date sur un témoin)
        if prop.get("predicate") == "annee" and prop.get("subject_type") == "witness":
            try:
                y = int(prop.get("value"))
            except (TypeError, ValueError):
                y = None
            if y is None or not (400 <= y <= 1500):
                v.checks.append(Check("V3_chronology", False, f"année invalide : {prop.get('value')!r}"))
            else:
                row = self.con.execute("SELECT sovereign_id FROM witness WHERE id=?", (prop.get("subject_id"),)).fetchone()
                b = self.reign_bounds(row["sovereign_id"]) if row and row["sovereign_id"] else None
                if b:
                    ok = b[0] - 1 <= y <= b[1] + 1
                    v.checks.append(Check("V3_chronology", ok, f"année {y} {'compatible' if ok else 'INCOMPATIBLE'} "
                                                               f"avec le règne {b[0]}–{b[1]}"))
        return v

    # -- V7 : liaison énoncé–preuve
    def _attribution(self, e: dict) -> tuple[list, str]:
        """Formes du nom des auteurs d'une publication citée (pour reconnaître « Selon <auteur> (<année>) ») et année."""
        if e.get("ref_type") != "publication":
            return [], ""
        r = self.con.execute("SELECT authors, year FROM publication WHERE id=?", (e.get("ref_id"),)).fetchone()
        if not r:
            return [], ""
        forms = []
        for a in re.split(r"[;|]", r[0] or ""):
            a = a.strip()
            if not a:
                continue
            forms.append(a)
            if "," in a:
                last, first = a.split(",", 1)
                forms += [last.strip(), f"{first.strip()} {last.strip()}", f"{last.strip()} {first.strip()}"]
            elif " " in a:
                forms.append(a.split()[-1])
        return sorted({f for f in forms if len(f) >= 3}, key=len, reverse=True), str(r[1] or "")

    def _identity(self, e: dict) -> str:
        """Identité technique d'une référence (identifiant, cote, nom du souverain) : porte les identifiants cités,
        jamais les nombres ni les noms de l'énoncé (les auteurs sont traités par `_attribution`)."""
        rt, rid = e.get("ref_type"), e.get("ref_id") or ""
        parts = [rid, e.get("independence_group") or ""]
        if rt == "publication":
            pass
        elif rt == "sovereign":
            r = self.con.execute("SELECT name FROM sovereign WHERE id=?", (rid,)).fetchone()
            parts += [r[0]] if r else []
        elif rt == "witness":
            r = self.con.execute("SELECT shelfmark FROM witness WHERE id=?", (rid,)).fetchone()
            parts += [r[0]] if r and r[0] else []
        return " ".join(parts)

    def check_binding(self, prop: dict, supports: list) -> "Check":
        field_ = prop.get("predicate")
        if field_ in NOTICE_FIELDS and prop.get("subject_type") == "witness" and prop.get("value") not in (None, ""):
            w = self.con.execute("SELECT * FROM witness WHERE id=?", (prop.get("subject_id"),)).fetchone()
            if w is None:
                return Check("V7_binding", False, f"témoin {prop.get('subject_id')} introuvable")
            if field_ == "sovereign":
                r = self.con.execute("SELECT name FROM sovereign WHERE id=?", (w["sovereign_id"],)).fetchone()
                truth = r[0] if r else ""
            else:
                truth = w[field_] or ""
            val = norm(str(prop["value"]))
            ok_val = val == norm(str(truth))
            ok_quote = any(norm(e.get("quote") or "") == val for e in supports)
            ok_stmt = val in norm(prop.get("statement") or "")
            ok = ok_val and ok_quote and ok_stmt
            return Check("V7_binding", ok, "valeur égale au champ « %s » de la notice, citée et énoncée" % field_ if ok else
                         f"liaison structurée rompue (valeur {'=' if ok_val else '≠'} champ, citation {'=' if ok_quote else '≠'}"
                         f" valeur, valeur {'dans' if ok_stmt else 'ABSENTE de'} l'énoncé)")
        quotes = [e.get("quote") or "" for e in supports]
        if field_ == "cite":                     # l'énoncé n'affirme que « la référence contient ce texte »
            inside = re.findall(r"«\s*(.+?)\s*»", prop.get("statement") or "")
            rest = re.sub(r"«.+?»", " ", prop.get("statement") or "")
            ident = fold(" ".join(self._identity(e) for e in supports))
            ok_in = bool(inside) and all(any(norm(i) == norm(q) for q in quotes) for i in inside)
            extra = [a for a in anchors(rest) if not re.search(r"(?<!\w)" + re.escape(fold(a)) + r"(?!\w)", ident)]
            ok = ok_in and not extra and len(content_words(rest, set())) <= 6
            return Check("V7_binding", ok, "énoncé de citation : le texte cité est celui de la preuve, rien d'autre n'est "
                                           "affirmé" if ok else "énoncé de citation non conforme (texte entre « » différent "
                                           f"de la citation, ou affirmation ajoutée : {', '.join(extra[:4])})")
        long_q = [q for q in quotes if len(q.split()) >= MIN_QUOTE_WORDS]
        if not long_q:
            return Check("V7_binding", False, f"aucune citation d'au moins {MIN_QUOTE_WORDS} mots : la preuve ne peut pas "
                                              "porter l'énoncé")
        long_q = [unicodedata.normalize("NFC", q) for q in long_q]
        joined = [re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2", q) for q in long_q]     # césures recollées
        ident = " ".join(self._identity(e) for e in supports)
        ctx_a = fold(" ".join(long_q) + " " + ident)                     # deux lectures des citations, comptées
        ctx_b = fold(" ".join(joined) + " " + ident)                     # séparément (jamais additionnées)
        num_a, num_b = fold(" ".join(long_q)), fold(" ".join(joined))   # les nombres : citations seules
        stmt = unicodedata.normalize("NFC", prop.get("statement") or "")
        # attribution « Selon <auteur> (<année>) » : reconnue et retirée (l'auteur et l'année sont ceux de la référence)
        keep = list(stmt)
        fk = "".join((unicodedata.normalize("NFKD", ch)[:1] or ch).lower() for ch in stmt)
        for e in supports:
            forms, year = self._attribution(e)
            for f in forms:
                ff = "".join((unicodedata.normalize("NFKD", ch)[:1] or ch).lower() for ch in unicodedata.normalize("NFC", f))
                for m in re.finditer(re.escape(ff) + (r"(?:\s*\(\s*" + re.escape(year) + r"\s*\))?" if year else ""), fk):
                    for k in range(m.start(), m.end()):
                        keep[k] = " "
        stmt = "".join(keep)
        ids_in_ident = {t for t in re.findall(r"[\w:.-]+", stmt) if re.search(r"\d", t) and re.search(r"[A-Za-z]", t)
                        and fold(t.strip(".:-")) in fold(ident)}
        stmt_num = stmt
        for t in ids_in_ident:                    # chiffres d'un identifiant cité (K-1-7-2) : portés par la référence
            stmt_num = stmt_num.replace(t, " ")
        def occurrences(a: str) -> int:
            if a.isdigit():                       # nombre : délimité par des non-chiffres (OCR « i3oo » compris)
                return max(len(re.findall(r"(?<!\d)" + a + r"(?!\d)", t)) for t in (num_a, num_b))
            return max(len(re.findall(r"(?<![\w])" + re.escape(a) + r"(?![\w])", t)) for t in (ctx_a, ctx_b))
        need = collections.Counter([fold(a) for a in anchors(stmt) if not a.isdigit()] +
                                   [a for a in re.findall(r"\d+", stmt_num)])
        missing = [a for a, k in need.items() if occurrences(a) < k]
        if missing:
            return Check("V7_binding", False, f"ancre(s) de l'énoncé absente(s) de la preuve : {', '.join(missing[:6])}")
        cw = content_words(stmt, {fold(a) for a in anchors(stmt)})
        if cw:
            ctx_words = re.findall(r"[a-z]{4,}", ctx_a + " " + ctx_b)
            covered = [w for w in cw if any(x.startswith(w[:5]) or w.startswith(x[:5]) for x in ctx_words if len(x) >= 4)]
            cov = len(covered) / len(cw)
            if cov < COVERAGE_MIN:
                return Check("V7_binding", False, f"la preuve ne porte que {cov:.0%} des mots de contenu de l'énoncé "
                                                  f"(exigé {COVERAGE_MIN:.0%}) ; non portés : "
                                                  f"{', '.join(w for w in cw if w not in covered)[:120]}")
        lex = neg_lexemes(stmt)
        if lex:
            cs = collections.Counter(w for w in re.findall(r"[a-z]+", fold(stmt)) if w in NEG_LEX)
            ok_neg = any(all(collections.Counter(re.findall(r"[a-z]+", fold(q)))[w] >= k for w, k in cs.items())
                         for q in long_q)
            if not ok_neg:
                return Check("V7_binding", False, f"énoncé négatif ({', '.join(sorted(lex))}) : la même négation, autant de "
                                                  "fois, doit figurer dans une même citation")
        if META_NEG.search(fold(stmt)) and not any(META_NEG.search(fold(q)) for q in long_q):
            return Check("V7_binding", False, "réfutation (« il n'est pas vrai que… ») absente de la preuve")
        return Check("V7_binding", True, "ancres et mots de contenu de l'énoncé portés par la preuve")

    # -- V8 : type épistémique contrôlé
    def check_kind(self, prop: dict, supports: list) -> list:
        kind, out = prop.get("kind"), []
        if kind not in ("hypothese", "inference", "reconstruction", "inconnu") and MODAL.search(fold(prop.get("statement") or "")):
            out.append(Check("V8_type", False, "marqueur modal dans l'énoncé : à présenter comme hypothèse"))
        types = {e.get("ref_type") for e in supports}
        if kind == "fait_documente":
            primary = bool(types & {"witness", "edition_act"})
            if not primary:
                for e in supports:
                    if e.get("ref_type") == "publication":
                        r = self.con.execute("SELECT category FROM publication WHERE id=?", (e.get("ref_id"),)).fetchone()
                        primary = primary or bool(r and r[0] in EDITION_CATEGORIES)
            out.append(Check("V8_type", primary, "source primaire ou édition présente" if primary else
                             "fait documenté sans source primaire ni édition"))
        elif kind == "observation_directe":
            out.append(Check("V8_type", "region" in types, "région citée" if "region" in types else
                             "observation directe sans région de l'image"))
        elif kind == "resultat_experimental":
            out.append(Check("V8_type", "experiment" in types, "journal d'expérience cité" if "experiment" in types else
                             "résultat expérimental sans journal d'expérience"))
        elif kind == "interpretation_historiographique":
            out.append(Check("V8_type", "publication" in types, "publication citée" if "publication" in types else
                             "interprétation historiographique sans publication"))
        return out

    def verify_dossier(self, dossier: dict) -> dict:
        verdicts = [self.verify(p) for p in dossier.get("propositions", [])]
        return {"n": len(verdicts), "validated": sum(v.validated for v in verdicts),
                "failed": sum(not v.passed for v in verdicts),
                "verdicts": [v.to_dict() for v in verdicts]}


def gate(verdicts: list[dict]) -> list[dict]:
    """Barrière de sortie : ne laisse passer comme « validées » que les propositions qui le sont ;
    les autres sont conservées mais réétiquetées explicitement."""
    out = []
    for v in verdicts:
        d = dict(v)
        if not v["may_be_presented_as_validated"]:
            d["statement"] = f"[{v['label'].upper()}] {v['statement']}"
        out.append(d)
    return out


if __name__ == "__main__":
    import sys
    vf = Verifier(sys.argv[1] if len(sys.argv) > 1 else "knowledge/karolin.db")
    print(json.dumps(vf.verify_dossier(json.load(sys.stdin)), ensure_ascii=False, indent=1))
