"""Contrôle de nouveauté : une hypothèse a-t-elle déjà été formulée dans la littérature lue ?

Entrée : un énoncé (fr, de, en, it ou latin). Il est décomposé en éléments :
- souverains nommés (toutes leurs formes connues, en toutes langues : `entities.SOVEREIGN_FORMS`) ;
- notions du domaine (lexique multilingue ci-dessous : sceau/Siegel/seal, légende/Umschrift…) ;
- années et mots rares restants.
La recherche (FTS5, toute la littérature en texte) exige d'abord tous les éléments dans une même
page, puis relâche les mots rares un à un. Les passages candidats sont notés phrase par phrase
(fenêtre de deux phrases) : part des éléments réunis.

Verdict, toujours relatif au corpus lu (jamais « inédit » dans l'absolu) :
- `deja_formule_probable` : un passage réunit tous les éléments → à lire avant toute revendication ;
- `partiellement_formule` : un passage en réunit au moins 60 % ;
- `non_trouve_dans_le_corpus_lu` : aucun passage n'en réunit 60 %.
Limites déclarées : recherche lexicale (une paraphrase sans mot commun échappe), OCR imparfait des
volumes anciens, littérature non acquise (voir les registres de couverture).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from karolin.knowledge.entities import ALIAS_TABLE, SOVEREIGN_FORMS, fold, sovereigns_in

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"

LEXICON: dict[str, list[str]] = {
    "sceau": ["sceau*", "sigill*", "siegel*", "seal", "seals", "bulle", "bulles", "bulla*", "matrice*", "typar*", "empreinte*"],
    "contre-sceau": ["contre sceau*", "contresceau*", "rucksiegel*", "counterseal*", "contrasigill*"],
    "legende": ["legende*", "umschrift*", "legend*", "inscription*", "titulatur*", "titulature*"],
    "monogramme": ["monogram*", "vollziehungsstrich*"],
    "chrisme": ["chrism*", "chrismon*", "chrisme*"],
    "ruche": ["ruche*", "rekognitionszeichen*", "signum recognitionis"],
    "intaille": ["intaille*", "intaglio*", "gemme*", "gem", "gems", "camee*", "cameo*", "glypti*"],
    "cristal": ["cristal*", "kristall*", "crystal*", "bergkristall*"],
    "plomb": ["plomb", "bleibulle*", "lead", "plumbum"],
    "or": ["goldbulle*", "chrysobull*", "bulle d or", "golden bull*"],
    "cire": ["cire", "wachs*", "wax"],
    "buste": ["buste*", "bust", "busts", "brustbild*", "busto"],
    "couronne": ["couronne*", "krone*", "crown*", "diademe*", "diadem*", "corona"],
    "sceptre": ["sceptre*", "zepter*", "scepter*", "sceptrum"],
    "trone": ["trone*", "thron*", "throne*", "majeste", "majestas", "majesty", "majestat*"],
    "lauree": ["laure*", "lorbeer*", "laurel*"],
    "chancelier": ["chancelier*", "kanzler*", "chancellor*", "cancellari*", "chancellerie*", "kanzlei*", "chancery"],
    "notaire": ["notaire*", "notar*", "notary", "notaries", "notarius", "referendar*"],
    "recognition": ["recognition*", "rekognition*", "recognovi*", "recognitio*"],
    "diplome": ["diplome*", "diplom*", "urkunde*", "charter*", "charte*", "precepte*", "praecept*"],
    "souscription": ["souscription*", "subskription*", "subscription*", "unterfertigung*", "subscripsi*"],
    "faux": ["faux", "falsch*", "falsifikat*", "forger*", "forged", "spurious", "interpol*"],
    "portrait": ["portrait*", "effigie*", "bildnis*", "effigy", "herrscherbild*"],
    "antique": ["antique*", "antik*", "antiquit*", "romain*", "romisch*", "roman", "romanus"],
    "empereur": ["empereur*", "kaiser*", "emperor*", "imperator*", "imperial*"],
    "renovatio": ["renovatio*", "renouveau*", "erneuerung*"],
    "lacs": ["lacs", "seidenschnur*", "silk", "soie"],
    "ecriture": ["ecriture*", "schrift*", "script*", "paleograph*", "palaograph*"],
    "monnaie": ["monnaie*", "munze*", "coin", "coins", "coinage", "denier*", "numism*"],
    "lys": ["lys", "lis", "lilie*", "fleurdelis*"],
    "chevelure": ["chevelure*", "cheveux", "haar*", "hair", "crinit*"],
    "manteau": ["manteau*", "mantel*", "chlamyde*", "chlamys", "paludament*", "cloak*"],
    "globe": ["globe*", "reichsapfel*", "orb"],
    "croix": ["croix", "kreuz*", "cross", "crux"],
    "reine": ["reine*", "konigin*", "queen*", "regina*"],
    "sacre": ["sacre", "onction*", "salbung*", "kronung*", "coronation*", "unction*"],
    "datation": ["datation*", "datierung*", "dating", "datum", "incarnation*"],
    "invocation": ["invocation*", "invocatio*", "anrufung*"],
    "suscription": ["suscription*", "intitulatio*", "intitulation*"],
    "arenga": ["arenga*", "preambule*", "preamble*"],
}
STOP = set("""
avec dans pour sont cette entre leurs aussi elle elles mais comme plus moins tout toute toutes tous
ainsi alors apres avant autre autres depuis encore entre etait etaient leur meme memes notre nous
votre vous quel quelle quels quelles sans selon sous vers chez dont donc puis tres faut fait faire
etre avoir aurait serait seraient pourrait pourraient chaque premier premiere dernier derniere
ceux celle celles celui ceci cela ainsi lequel laquelle lesquels lesquelles quand quoi parce
werden wurde wurden einer eines einem einen nicht auch noch nach durch unter zwischen sowie diese dieser
dieses diesem diesen jener welche welcher welches seine seiner seinem seinen ihrer ihrem ihren
which their there these those other about after before would could should being been have from
with within without where while whose whom what when also into upon than then them they this that
"""
            .split())


def _tok_regex(tok: str) -> str:
    parts = tok.split()
    out = []
    for p in parts:
        out.append(re.escape(p[:-1]) + r"\w*" if p.endswith("*") else re.escape(p))
    return r"\b" + r"[\s'-]+".join(out) + r"\b"


CONCEPT_RE = {k: re.compile("|".join(_tok_regex(t) for t in toks)) for k, toks in LEXICON.items()}


def _fts_token(tok: str) -> str:
    parts = [p for p in re.split(r"\s+", fold(tok)) if p]
    clean = [re.sub(r"[^a-z0-9*]", "", p) for p in parts]
    clean = [c for c in clean if c.strip("*")]
    if len(clean) == 1:
        return clean[0] if clean[0].endswith("*") else f'"{clean[0]}"'
    return '"' + " ".join(c.rstrip("*") for c in clean) + '"' + ("*" if clean[-1].endswith("*") else "")


def _sovereign_group(sid: str) -> tuple[list[str], re.Pattern]:
    forms = sorted({fold(f).strip() for f in SOVEREIGN_FORMS.get(sid, [])}, key=len)
    fts = []
    for f in forms:
        words = [re.sub(r"[^a-z0-9]", "", w) for w in f.split()]
        words = [w for w in words if w]
        if words:
            fts.append('"' + " ".join(words) + '"')
    rx = re.compile("|".join(r"\b" + r"\W+".join(re.escape(w) for w in re.findall(r"[a-z0-9]+", f)) + r"\b" for f in forms))
    return fts, rx


def decompose(claim: str) -> list[dict]:
    """Éléments de l'énoncé : {kind, key, fts: [...], rx}."""
    f = fold(claim)
    groups = []
    covered = f
    for sid in sorted(sovereigns_in(f)):
        fts, rx = _sovereign_group(sid)
        groups.append({"kind": "souverain", "key": sid, "fts": fts, "rx": rx})
        covered = rx.sub(" ", covered)
    for key, rx in CONCEPT_RE.items():
        if rx.search(covered):
            groups.append({"kind": "notion", "key": key, "fts": [_fts_token(t) for t in LEXICON[key]], "rx": rx})
            covered = rx.sub(" ", covered)
    for y in sorted(set(re.findall(r"\b(4\d\d|5\d\d|6\d\d|7\d\d|8\d\d|9\d\d|1[0-4]\d\d)\b", covered))):
        groups.append({"kind": "annee", "key": y, "fts": [f'"{y}"'], "rx": re.compile(rf"\b{y}\b")})
        covered = covered.replace(y, " ")
    words = [w for w in re.findall(r"[a-z]{5,}", covered) if w not in STOP]
    seen = set()
    for w in words:
        stem = w[:max(5, len(w) - 2)]
        if stem in seen:
            continue
        seen.add(stem)
        groups.append({"kind": "mot", "key": w, "fts": [stem + "*"], "rx": re.compile(rf"\b{re.escape(stem)}\w*")})
    return groups


def _query(groups: list[dict]) -> str:
    return " AND ".join("(" + " OR ".join(g["fts"]) + ")" for g in groups)


def _sentences(text: str) -> list[str]:
    text = re.sub(r"-\s*\n\s*(?=[a-zà-ÿ])", "", text or "")
    text = re.sub(r"\s+", " ", text)
    return [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ý«\"“(0-9])", text) if s]


def prior_statements(claim: str, k: int = 10, max_pages: int = 200, db: Path | str = DB, semantic: bool = True) -> dict:
    groups = decompose(claim)
    if not groups:
        return {"claim": claim, "verdict": "enonce_vide", "elements": []}
    con = sqlite3.connect(str(db))
    con.row_factory = sqlite3.Row
    total_pages = con.execute("SELECT count(*) FROM literature_page").fetchone()[0]
    core = [g for g in groups if g["kind"] != "mot"]
    words = [g for g in groups if g["kind"] == "mot"]
    tried, rows, used = [], [], []
    for drop in range(len(words) + 1):
        use = core + words[:len(words) - drop]
        if not use:
            break
        q = _query(use)
        tried.append(q)
        try:
            rows = con.execute("SELECT publication_id, page, text FROM fts_literature WHERE fts_literature MATCH ? "
                               "ORDER BY bm25(fts_literature) LIMIT ?", (q, max_pages)).fetchall()
        except sqlite3.OperationalError as e:
            rows = []
            tried[-1] += f"  [erreur FTS : {e}]"
        if len(rows) >= 3:
            used = use
            break
    if not rows and core:
        used = core
    # pages réunissant les éléments « durs » (souverains, notions, années) : mesure de la couverture
    hard_pages = 0
    if core:
        try:
            hard_pages = con.execute("SELECT count(*) FROM fts_literature WHERE fts_literature MATCH ?", (_query(core),)).fetchone()[0]
        except sqlite3.OperationalError:
            hard_pages = None
    scored = []
    for r in rows:
        sents = _sentences(r["text"])
        fs = [fold(s) for s in sents]
        best = (0.0, None)
        for i in range(len(sents)):
            win = " ".join(fs[i:i + 2])
            hit = [g["key"] for g in groups if g["rx"].search(win)]
            cov = len(hit) / len(groups)
            if cov > best[0]:
                best = (cov, (i, hit))
        if best[1] is None:
            continue
        i, hit = best[1]
        passage = " ".join(sents[i:i + 2])
        scored.append({"publication_id": r["publication_id"], "page": r["page"], "coverage": round(best[0], 3),
                       "elements_reunis": hit, "missing": [g["key"] for g in groups if g["key"] not in hit],
                       "passage": passage[:400]})
    scored.sort(key=lambda x: -x["coverage"])
    top = scored[:k]
    for t in top:
        p = con.execute("SELECT title, authors, year FROM publication WHERE id=?", (t["publication_id"],)).fetchone()
        lab = con.execute("SELECT label FROM literature_page WHERE publication_id=? AND page=?",
                          (t["publication_id"], t["page"])).fetchone()
        if p:
            t.update({"title": p["title"], "authors": p["authors"], "year": p["year"]})
        if lab and lab["label"]:
            t["page_imprimee"] = lab["label"]
    best = top[0]["coverage"] if top else 0.0
    verdict = ("deja_formule_probable" if best >= 0.999 else
               "partiellement_formule" if best >= 0.6 else "non_trouve_dans_le_corpus_lu")
    sem = None
    if semantic:
        try:
            from karolin.knowledge.semantic import semantic_neighbors
            sem = semantic_neighbors(claim, k=min(k, 10))
        except Exception as e:  # index absent ou modèle indisponible : déclaré, jamais simulé
            sem = {"available": False, "reason": f"{type(e).__name__}: {e}"[:200]}
    return {
        "claim": claim,
        "voisins_semantiques": sem,
        "elements": [{"kind": g["kind"], "key": g["key"]} for g in groups],
        "verdict": verdict,
        "meilleure_couverture": best,
        "pages_lues": total_pages,
        "pages_reunissant_souverains_notions_annees": hard_pages,
        "requete": tried[-1] if tried else None,
        "passages": top,
        "avertissement": ("verdict lexical relatif au corpus lu (OCR imparfait, littérature non acquise possible) ; les "
                          "voisins sémantiques (toutes langues, paraphrases) sont à lire aussi : « non trouvé » n'est pas "
                          "une preuve d'inédit"),
    }


def main(argv=None) -> None:
    import sys
    args = argv if argv is not None else sys.argv[1:]
    print(json.dumps(prior_statements(" ".join(args)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
