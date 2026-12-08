"""Dossier sigillaire complet d'un souverain : tout ce que la mémoire et la littérature lue en savent.

Pensé pour l'étude (Claude + modèle) : « étudier en profondeur le sceau de Raoul » doit partir de
TOUTES les preuves disponibles, paginées et qualifiées, et dire ce qui manque.

Contenu :
- souverain (règne, rang chronologique) ;
- témoins Karolin du souverain : date, lieu, tradition, état du sceau, notes, vues photographiques ;
  pour chaque vue de sceau, sa localisation dans l'image entière (`research/vision/seal_localization.jsonl`,
  coordonnées dans le repère du master) et le gain de définition ;
- types du catalogue Douët d'Arcq rattachés (corrections argumentées incluses : `data/corrections`) ;
- légendes relevées dans la littérature (lectures, pages) ;
- passages de la littérature : recherche plein texte (forme française, latine, allemande du nom près
  d'un mot du sceau), classés par indices (roi/rex près du nom, année du règne dans la page) ; les
  homonymes (comtes, évêques nommés Raoul…) sont possibles : chaque extrait est à lire dans sa page ;
- voisinage : types de sceaux du prédécesseur et du successeur (comparaison) ;
- questions ouvertes et anomalies signalées ;
- lacunes explicites.

Usage : python -m karolin.knowledge.seal_dossier raoul [--json]
Sortie : data/knowledge/seal_dossiers/<id>.json (extraits : hors dépôt).
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
LOC = ROOT / "research" / "vision" / "seal_localization.jsonl"
OUT = ROOT / "data" / "knowledge" / "seal_dossiers"

# formes du nom (latin des actes et des légendes, allemand de la littérature) ; complétées par les légendes
LATIN = {
    "raoul": ["Rodulfus", "Radulfus", "Rodulfi", "Rudolf", "Rodolphe"],
    "carloman": ["Karlomannus", "Carlomannus", "Karlomanni", "Karlmann"],
    "eudes": ["Odo", "Odonis", "Eudes"],
    "charles": ["Karolus", "Carolus", "Karoli", "Karl"],
    "louis": ["Ludovicus", "Hludowicus", "Hludouuicus", "Ludwig"],
    "lothaire": ["Lotharius", "Hlotharius", "Lothar"],
    "robert": ["Rotbertus", "Robertus", "Rotberti"],
    "pepin": ["Pippinus", "Pipinus", "Pippin"],
    "hugues": ["Hugo", "Hugonis"],
    "henri": ["Henricus", "Heinricus", "Heinrich"],
    "philippe": ["Philippus"],
    "arnoul": ["Arnulfus", "Arnulf"],
    "conrad": ["Chuonradus", "Conradus", "Konrad"],
    "boson": ["Boso", "Bosonis"],
    "zwentibold": ["Zuentiboldus", "Zwentibold"],
    "childebert": ["Childebertus", "Childebert"],
    "clovis": ["Chlodovechus", "Chlodoveus"],
    "dagobert": ["Dagobertus"],
    "thierry": ["Theodericus", "Theudericus"],
    "clotaire": ["Chlotharius", "Clotharius"],
    "chilperic": ["Chilpericus"],
    "childeric": ["Childericus"],
    "jean": ["Johannes"],
    "otton": ["Otto", "Ottonis"],
}
SEAL_WORDS = ["sceau", "sceaux", "sigillum", "sigilli", "siegel", "seal", "bulle", "bulla", "anneau", "anulus",
              "intaille", "empreinte", "matrice"]
KING_WORDS = r"\b(roi|rois|rex|regis|r[eé]gnant|k[oö]nig\w*|king)\b"
# titres qui signalent un homonyme (comte, évêque…) près du nom
HOMONYM = r"\b(comte|comtesse|comitis|comes|duc|ducis|dux|sire|seigneur|chevalier|militis|[eé]v[eê]que|episcop\w*|abb[eé]|abbas|habsbourg|habsburg|landgrave|vicomte|herzog|graf)\b"


def _fold(s: str) -> str:
    import unicodedata
    return "".join(ch for ch in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(ch) != "Mn")


def name_forms(con: sqlite3.Connection, sid: str) -> list[str]:
    name = con.execute("SELECT name FROM sovereign WHERE id=?", (sid,)).fetchone()[0]
    base = re.sub(r"\s+(I{1,3}|IV|V|VI{0,3}|IX|X{1,3}|er|Ier|II)\b.*$", "", name).strip()
    forms = {base}
    forms.update(LATIN.get(_fold(base.split()[0]), []))
    for (lg,) in con.execute("SELECT legend FROM seal_type WHERE sovereign_id=?", (sid,)):
        w = re.findall(r"[A-ZƆ]{4,}", lg or "")
        if w and w[0].isascii() and w[0] not in ("GRATIA", "SIGILLVM", "DEI", "REX"):
            forms.add(w[0].replace("V", "u").capitalize())
    return sorted(f for f in forms if len(f) >= 3)


def reign_years(reign: str | None) -> tuple[int, int] | None:
    ys = [int(y) for y in re.findall(r"\b(\d{3,4})\b", reign or "")]
    return (min(ys), max(ys)) if ys else None


def _loc_index() -> dict:
    if not LOC.exists():
        return {}
    return {r["image_id"]: r for r in map(json.loads, LOC.open(encoding="utf-8"))}


def witnesses(con, sid: str, loc: dict) -> list[dict]:
    out = []
    for w in con.execute("""SELECT id, date_text, year, place, tradition, seal_status, notes, bibliography,
                            title, analysis FROM witness WHERE sovereign_id=? ORDER BY year, id""", (sid,)):
        wid = w[0]
        views = []
        for iid, view, width, height, cap, credit in con.execute(
                """SELECT i.id, i.view, i.width, i.height, i.caption, i.credit FROM image i
                   JOIN image_witness iw ON iw.image_id=i.id WHERE iw.witness_id=? ORDER BY i.ord""", (wid,)):
            v = {"image_id": iid, "view": view, "size": [width, height], "caption": cap, "credit": credit}
            if view and view.startswith("sceau"):
                L = loc.get(iid)
                if L:
                    v["localisation"] = {k: L.get(k) for k in ("status", "detail_gain")}
                    if L.get("best"):
                        b = L["best"]
                        v["localisation"].update({"parent": b["parent"], "box_master": b["box_master"],
                                                  "inliers": b["inliers"], "ncc": b["ncc"]})
                else:
                    v["localisation"] = {"status": "non_calculée"}
            views.append(v)
        notes = json.loads(w[6]) if w[6] and w[6].startswith("[") else ([w[6]] if w[6] else [])
        out.append({"witness": wid, "date": w[1], "year": w[2], "place": w[3], "tradition": w[4],
                    "seal_status": w[5], "title": w[8], "analysis": w[9],
                    "notes_sceau": [n for n in notes if re.search(r"(?i)sceau|sigill|bulle|anneau|empreinte", n)],
                    "bibliography": w[7], "views": views,
                    "seal_views": sum(1 for v in views if (v["view"] or "").startswith("sceau"))})
    return out


def seal_types(con, sid: str) -> list[dict]:
    rows = con.execute("""SELECT id, num, person, type, years, form_dim, description, legend, page, conservation,
                          raw_json, provenance FROM seal_type WHERE sovereign_id=? ORDER BY num""", (sid,)).fetchall()
    out = []
    for r in rows:
        raw = json.loads(r[10] or "{}")
        out.append({"id": r[0], "num": r[1], "person_printed": r[2], "type": r[3], "years": r[4], "form_dim": r[5],
                    "description": r[6], "legend": r[7], "legend_resolved": raw.get("legende_resolue"),
                    "act": raw.get("acte"), "page": r[8], "conservation": r[9], "provenance": r[11],
                    "source": "Douët d'Arcq, Collection de sceaux, t. I (1863)"})
    return out


def corrections_for(sid: str) -> list[dict]:
    from karolin.kb.corrections import load
    return [c for c in load() if c.get("value") == sid or c.get("original") == sid]


def literature(con, sid: str, forms: list[str], years, limit: int = 60) -> dict:
    seen, hits = set(), []
    for f, w in ((f, w) for f in forms for w in SEAL_WORDS):
        try:
            rows = con.execute(
                """SELECT f.publication_id, f.page, f.text, p.title, p.authors, p.year, lp.label
                   FROM fts_literature f JOIN publication p ON p.id=f.publication_id
                   LEFT JOIN literature_page lp ON lp.publication_id=f.publication_id AND lp.page=f.page
                   WHERE fts_literature MATCH ? LIMIT 2000""", (f'NEAR("{f}" "{w}", 15)',)).fetchall()
        except sqlite3.OperationalError:
            continue
        for pid, pg, text, title, authors, pyear, label in rows:
            if (pid, pg) in seen:
                continue
            seen.add((pid, pg))
            m = re.search(re.escape(f), text, re.I)
            i = m.start() if m else 0
            near = text[max(0, i - 90): i + 90]
            win = text[max(0, i - 600): i + 600]
            score = 0.0
            if re.search(KING_WORDS, near, re.I):
                score += 1
            if years and any(years[0] - 2 <= int(y) <= years[1] + 2 for y in re.findall(r"\b(\d{3,4})\b", win)):
                score += 2
            if re.search(r"(?i)\b(sceau|sigill\w*|siegel|seal|bulle|empreinte)\b", win):
                score += 1
            if re.search(HOMONYM, near, re.I):
                score -= 2
            hits.append({"score": score, "form": f, "publication_id": pid, "page_scan": pg, "page_printed": label,
                         "title": title, "authors": authors, "year": pyear,
                         "snippet": " ".join(text[max(0, i - 300): i + 300].split())})
    hits.sort(key=lambda h: (-h["score"], h["year"] or "9999"))
    probable = [h for h in hits if h["score"] >= 2]
    return {"n_pages": len(hits), "n_probables": len(probable),
            "classement": "score = titre royal près du nom (+1), année du règne ±2 dans la fenêtre (+2), mot du sceau "
                          "dans la fenêtre (+1), titre d'homonyme près du nom (−2) ; « probables » : score ≥ 2", "requete": f"NEAR(forme du nom, mot du sceau, 15) ; formes : {forms} ; mots : {SEAL_WORDS}",
            "avertissement": "homonymes possibles (comtes, évêques, autres rois du même nom) : lire chaque page",
            "pages": probable[:limit], "autres_pages": [(h["publication_id"], h["page_scan"]) for h in hits if h["score"] < 2][:300]}


def legends(con, forms: list[str], sid: str) -> list[dict]:
    pat = "|".join(re.escape(_fold(f))[:6] for f in forms)
    out = []
    for r in con.execute("""SELECT publication_id, page, label, legend, normalized, context_sovereigns, snippet
                            FROM lit_legend_mention WHERE doublon_de IS NULL"""):
        ctx = r[5] or ""
        if sid in ctx or re.search(pat, _fold(r[3] or "") + " " + _fold(r[4] or "")):
            out.append({"publication_id": r[0], "page_scan": r[1], "page_printed": r[2], "legend": r[3],
                        "normalized": r[4], "context_sovereigns": ctx, "snippet": r[6]})
    return out


def open_questions(con, sid: str) -> list[dict]:
    return [{"publication_id": r[0], "page_scan": r[1], "cue": r[2], "snippet": r[3]} for r in con.execute(
        """SELECT publication_id, page, cue, snippet FROM lit_open_question
           WHERE doublon_de IS NULL AND sovereigns LIKE ? AND (topics LIKE '%sceau%' OR topics LIKE '%legende%')""",
        (f'%"{sid}"%',))]


def neighbours(con, sid: str) -> dict:
    sov = con.execute("SELECT id, name, reign, kind FROM sovereign").fetchall()
    rows = []
    for s in sov:
        y = reign_years(s[2])
        if y:
            rows.append((y[0], s))
    me = next((y for y, s in rows if s[0] == sid), None)
    if me is None:
        return {}
    same_kind = [(y, s) for y, s in rows if s[3] == "roi"]
    before = sorted([x for x in same_kind if x[0] < me], key=lambda x: -x[0])[:2]
    after = sorted([x for x in same_kind if x[0] > me], key=lambda x: x[0])[:2]

    def brief(s):
        return {"id": s[0], "name": s[1], "reign": s[2],
                "types": [{"num": t["num"], "legend": t["legend"], "description": t["description"],
                           "form_dim": t["form_dim"]} for t in seal_types(con, s[0])]}
    return {"avant": [brief(s) for _, s in before], "apres": [brief(s) for _, s in after]}


def build(sid: str, db: Path = DB) -> dict:
    con = sqlite3.connect(db)
    row = con.execute("SELECT id, name, dynasty, reign, kind, best_seal_witness FROM sovereign WHERE id=?",
                      (sid,)).fetchone()
    if not row:
        raise KeyError(f"souverain inconnu : {sid}")
    years = reign_years(row[3])
    forms = name_forms(con, sid)
    W = witnesses(con, sid, _loc_index())
    T = seal_types(con, sid)
    lit = literature(con, sid, forms, years)
    leg = legends(con, forms, sid)
    oq = open_questions(con, sid)
    d = {
        "souverain": dict(zip(("id", "name", "dynasty", "reign", "kind", "best_seal_witness"), row)),
        "formes_du_nom": forms,
        "temoins": W,
        "etat_des_sceaux": {s: sum(1 for w in W if w["seal_status"] == s) for s in {w["seal_status"] for w in W}},
        "types_douet": T,
        "corrections": corrections_for(sid),
        "legendes_litterature": leg,
        "litterature": lit,
        "questions_ouvertes": oq,
        "voisinage": neighbours(con, sid),
    }
    gaps = []
    if not T:
        gaps.append("aucun type de sceau rattaché dans le catalogue Douët d'Arcq (mémoire exacte)")
    if not any(w["seal_views"] for w in W):
        gaps.append("aucune photographie de sceau parmi les témoins Karolin")
    if not any(w["seal_status"] in ("conserve", "fragment") for w in W):
        gaps.append("aucun témoin Karolin avec sceau conservé ou fragmentaire")
    if not leg:
        gaps.append("aucune lecture de légende relevée dans la littérature lue")
    if lit["n_pages"] == 0:
        gaps.append("aucune page de la littérature lue ne nomme ce souverain près d'un mot du sceau")
    gaps.append("non acquis (à déposer) : M. Dalas, Les sceaux des rois et de régence (1991) ; "
                "pour les reines, M.-A. Nielen (2011)")
    d["lacunes"] = gaps
    d["qualification"] = ("rassemblement automatique et paginé ; aucune affirmation nouvelle : chaque extrait est à "
                          "lire dans sa page ; les corrections portent leur statut épistémique")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sovereign")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    d = build(a.sovereign)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.sovereign}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.json:
        print(json.dumps(d, ensure_ascii=False, indent=1))
    else:
        print(json.dumps({"souverain": d["souverain"]["name"], "formes": d["formes_du_nom"],
                          "temoins": len(d["temoins"]), "etat_des_sceaux": d["etat_des_sceaux"],
                          "vues_de_sceau": sum(w["seal_views"] for w in d["temoins"]),
                          "types_douet": [t["id"] for t in d["types_douet"]],
                          "legendes": len(d["legendes_litterature"]), "pages_litterature": d["litterature"]["n_pages"],
                          "questions_ouvertes": len(d["questions_ouvertes"]), "lacunes": d["lacunes"]},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
