"""Atlas sigillaire royal : tout ce que la mémoire et la littérature lue savent du sceau de chaque souverain.

Pour chaque souverain et chaque reine :
- types du catalogue Douët d'Arcq (légende, description, forme et dimensions, page du catalogue) ;
- témoins Karolin : état du sceau (conservé, fragment, disparu), photographies de sceaux et revers ;
- légendes lues dans la littérature (lectures regroupées, publications, pages) ;
- passages de la littérature qui décrivent ou interprètent le sceau, avec les traits observés
  (buste, trône, couronne, sceptre, lys, intaille antique, cristal, contre-sceau, dimensions…) ;
- questions ouvertes, débats et anomalies signalés sur ses sceaux ;
- **lacunes** : ce qui manque (aucune légende relevée, aucun passage descriptif, aucune image…),
  pour que l'étude sache où chercher.

Sorties : `data/knowledge/atlas/<souverain>.json` (avec extraits, hors dépôt) et
`research/knowledge/seal_atlas_summary.json` (comptes, légendes du catalogue de 1863, formes
normalisées des légendes relevées, sans extraits).

Usage : python -m karolin.knowledge.atlas    (après karolin.knowledge.scan)
"""
from __future__ import annotations

import collections
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "data" / "knowledge" / "atlas"
SUMMARY = ROOT / "research" / "knowledge" / "seal_atlas_summary.json"
SEAL_TOPICS = ("sceau", "legende", "intaille", "iconographie")
import re
from karolin.knowledge.entities import fold
MONO_FEATURES = {k: re.compile(v) for k, v in {
    "cruciforme": r"cruciform\w*|en (?:forme de )?croix|kreuzmonogramm\w*|kreuzform\w*|cross-shaped|cruciform",
    "losange": r"losange\w*|raute\w*|rautenform\w*|lozenge\w*|rhomb\w*",
    "trait_achevement": r"trait d'achevement|vollziehungsstrich\w*|vollzug\w*|completion stroke|signum speciale|autograph\w*|de sa main|eigenhandig\w*",
    "blocmonogramme": r"blockmonogramm\w*|block monogram\w*|monogramme en bloc",
    "lettres": r"\blettres?\b|\bbuchstab\w*|\bletters?\b|\bvoyelles?\b|\bvokal\w*",
    "ruche_chrisme": r"\bruche\w*|\bchrism\w*|\bchrismon\w*",
    "byzance_antique": r"byzan\w*|antiqu\w*|antik\w*|romain\w*|romisch\w*|monnaie\w*|munze\w*|coin\w*",
    "faux": r"\bfaux\b|falsch\w*|forg\w*|nachgeahmt\w*|imit\w*",
    "position": r"\bau bas\b|\bdroite\b|\bgauche\b|\bzwischen\b|\bentre\b",
}.items()}


def _j(s):
    try:
        return json.loads(s) if s else []
    except json.JSONDecodeError:
        return []


def build_one(con: sqlite3.Connection, sid: str) -> dict:
    sov = con.execute("SELECT id, name, dynasty, reign, kind, best_seal_witness FROM sovereign WHERE id=?", (sid,)).fetchone()
    if not sov:
        return {"erreur": f"souverain inconnu : {sid}"}
    like = f'%"{sid}"%'
    types = [dict(r) for r in con.execute(
        "SELECT id, num, person, type, years, form_dim, legend, description, page, conservation, note FROM seal_type "
        "WHERE sovereign_id=? ORDER BY num", (sid,))]
    wit = con.execute("SELECT seal_status, count(*) FROM witness WHERE sovereign_id=? GROUP BY 1", (sid,)).fetchall()
    imgs = con.execute("SELECT i.view, count(*) FROM image i JOIN image_witness iw ON iw.image_id=i.id "
                       "JOIN witness w ON w.id=iw.witness_id WHERE w.sovereign_id=? AND i.view IN ('sceau','sceau-revers') "
                       "GROUP BY 1", (sid,)).fetchall()
    legends = collections.defaultdict(lambda: {"lectures": collections.Counter(), "refs": [], "noms_latins": collections.Counter()})
    for r in con.execute("SELECT legend, normalized, latin_names, publication_id, page, label FROM lit_legend_mention "
                         "WHERE context_sovereigns LIKE ? AND doublon_de IS NULL", (like,)):
        L = legends[r["normalized"]]
        L["lectures"][r["legend"]] += 1
        L["refs"].append({"publication_id": r["publication_id"], "page": r["page"], "label": r["label"]})
        for n in _j(r["latin_names"]):
            L["noms_latins"][n] += 1
    leg_list = sorted(({"forme_normalisee": k, "lectures": dict(v["lectures"].most_common(4)),
                        "publications": len({x["publication_id"] for x in v["refs"]}), "refs": v["refs"][:12],
                        "noms_latins": dict(v["noms_latins"])} for k, v in legends.items()),
                      key=lambda x: -x["publications"])
    passages = [dict(r) for r in con.execute(
        "SELECT s.publication_id, s.page, s.label, s.features, s.snippet, p.title, p.authors, p.year "
        "FROM lit_seal_passage s LEFT JOIN publication p ON p.id=s.publication_id WHERE s.sovereigns LIKE ? AND s.doublon_de IS NULL", (like,))]
    feat = collections.Counter(f for p in passages for f in _j(p["features"]))
    for p in passages:
        p["features"] = _j(p["features"])
    oq = [dict(r) for r in con.execute(
        "SELECT q.publication_id, q.page, q.label, q.cue, q.categories, q.topics, q.snippet, p.title, p.authors, p.year "
        "FROM lit_open_question q LEFT JOIN publication p ON p.id=q.publication_id WHERE q.sovereigns LIKE ? AND q.doublon_de IS NULL AND (q.score_pertinence IS NULL OR q.score_pertinence >= 0.6)", (like,))]
    oq = [q for q in oq if set(_j(q["topics"])) & set(SEAL_TOPICS)]
    mono_rows = [dict(r) for r in con.execute(
        "SELECT m.publication_id, m.page, m.label, m.snippet, m.latin_names, p.title, p.authors, p.year "
        "FROM lit_monogram_mention m LEFT JOIN publication p ON p.id=m.publication_id WHERE m.sovereigns LIKE ? AND m.doublon_de IS NULL", (like,))]
    mfeat = collections.Counter()
    for m in mono_rows:
        fs = fold(m["snippet"] or "")
        m["features"] = [k for k, r in MONO_FEATURES.items() if r.search(fs)]
        mfeat.update(m["features"])
    mono = len(mono_rows)
    mono_wit = [dict(r) for r in con.execute("SELECT id, year, monogram, act_type FROM witness WHERE sovereign_id=? AND "
                                             "(monogram IS NOT NULL OR act_type='diplome_mono')", (sid,))]
    mono_img = con.execute("SELECT count(*) FROM image i JOIN image_witness iw ON iw.image_id=i.id JOIN witness w ON w.id=iw.witness_id "
                           "WHERE w.sovereign_id=? AND (i.view='monogramme' OR i.mark_kind='monogramme')", (sid,)).fetchone()[0]
    mono_reg = con.execute("SELECT count(*) FROM region r JOIN image i ON i.id=r.image_id JOIN image_witness iw ON iw.image_id=i.id "
                           "JOIN witness w ON w.id=iw.witness_id WHERE w.sovereign_id=? AND r.kind='monogramme'", (sid,)).fetchone()[0]
    gaps = []
    if not types:
        gaps.append("aucun type dans le catalogue Douët d'Arcq (mémoire exacte)")
    if not leg_list:
        gaps.append("aucune légende relevée dans la littérature lue avec ce souverain nommé autour")
    if not passages:
        gaps.append("aucun passage descriptif ou interprétatif relevé (souverain nommé dans la phrase)")
    if not imgs:
        gaps.append("aucune photographie de sceau rattachée à ses témoins")
    if not mono_rows and not mono_wit:
        gaps.append("monogramme : aucun passage ni notice (souverain nommé)")
    return {
        "souverain": dict(sov),
        "catalogue_douet_darcq": types,
        "temoins_par_etat_du_sceau": {str(k): v for k, v in wit},
        "photographies_de_sceaux": {k: v for k, v in imgs},
        "legendes_litterature": leg_list,
        "passages": {"n": len(passages), "traits_observes": dict(feat.most_common()), "liste": passages},
        "questions_ouvertes_sceaux": {"n": len(oq), "liste": oq},
        "passages_monogramme": mono,
        "monogrammes": {"passages": {"n": mono, "traits": dict(mfeat.most_common()), "liste": mono_rows},
                        "notices_karolin": mono_wit, "images": mono_img, "regions": mono_reg},
        "lacunes": gaps,
        "qualification": ("rassemblement automatique (souverain nommé dans la phrase ou la précédente ; OCR) : "
                          "chaque extrait doit être lu dans sa page avant usage"),
    }


def build() -> dict:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"souverains": {}}
    for (sid,) in con.execute("SELECT id FROM sovereign ORDER BY rowid").fetchall():
        a = build_one(con, sid)
        (OUT / f"{sid}.json").write_text(json.dumps(a, ensure_ascii=False, indent=1))
        summary["souverains"][sid] = {
            "nom": a["souverain"]["name"], "regne": a["souverain"]["reign"],
            "types_douet": [{"num": t["num"], "type": t["type"], "legende": t["legend"], "forme": t["form_dim"]}
                            for t in a["catalogue_douet_darcq"]],
            "temoins_par_etat_du_sceau": a["temoins_par_etat_du_sceau"],
            "photographies_de_sceaux": a["photographies_de_sceaux"],
            "legendes_relevees": [{"forme": l["forme_normalisee"], "publications": l["publications"]}
                                  for l in a["legendes_litterature"][:15]],
            "passages": a["passages"]["n"], "traits_observes": a["passages"]["traits_observes"],
            "questions_ouvertes_sceaux": a["questions_ouvertes_sceaux"]["n"],
            "passages_monogramme": a["passages_monogramme"],
            "monogramme_traits": a["monogrammes"]["passages"]["traits"],
            "monogramme_notices": len(a["monogrammes"]["notices_karolin"]), "monogramme_images": a["monogrammes"]["images"],
            "lacunes": a["lacunes"]}
    s = summary["souverains"]
    summary["totaux"] = {
        "souverains": len(s),
        "avec_type_douet": sum(1 for v in s.values() if v["types_douet"]),
        "avec_legende_relevee": sum(1 for v in s.values() if v["legendes_relevees"]),
        "avec_passages": sum(1 for v in s.values() if v["passages"]),
        "sans_rien": [k for k, v in s.items() if not (v["types_douet"] or v["legendes_relevees"] or v["passages"])],
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    r = build()
    print(json.dumps(r["totaux"], ensure_ascii=False, indent=1))
    for k in ("charles2", "louis7", "l1", "charlemagne", "lothaire"):
        v = r["souverains"].get(k)
        if v:
            print(k, len(v["types_douet"]), "types ;", len(v["legendes_relevees"]), "légendes ;", v["passages"], "passages ;",
                  v["questions_ouvertes_sceaux"], "questions ;", list(v["traits_observes"].items())[:6], v["lacunes"])
