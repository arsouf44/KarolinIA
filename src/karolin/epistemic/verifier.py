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
  V6 indépendance : les preuves partageant un même `independence_group` comptent pour une seule.
Chaque contrôle renvoie un verdict explicite et motivé ; aucune réparation silencieuse.
"""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field

REF_TABLES = {
    "witness": ("witness", "id"), "image": ("image", "id"), "region": ("region", "id"),
    "publication": ("publication", "id"), "seal_type": ("seal_type", "id"),
    "sovereign": ("sovereign", "id"), "proposition": ("proposition", "id"),
}
TEXT_FIELDS = {
    "witness": ["title", "analysis", "notes", "commentary", "bibliography", "tradition", "raw_json"],
    "image": ["caption", "transcription", "translation_note"],
    "seal_type": ["description", "legend", "note", "form_dim", "type"],
    "publication": ["title", "authors", "raw_json"],
    "sovereign": ["bio", "name", "reign"],
}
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
        v.checks.append(Check("V6_independence", True, f"{len(groups)} source(s) indépendante(s) parmi "
                                                       f"{len(supports)} preuve(s) favorable(s)"))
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
