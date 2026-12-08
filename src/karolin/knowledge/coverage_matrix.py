"""Matrice de couverture par souverain ou reine : ce que la mémoire sait, et ce qui manque, pour chaque rubrique.

L'exigence du commanditaire (2026-12-08) est que tout soit connu et compris : chaque sceau et type de sceau (sens,
symbole), chaque monogramme, acte, formule, souscription, forme et biographie. Cette matrice ne prétend pas mesurer la
compréhension. Elle compte des faits présents dans la mémoire, avec leur source, et nomme chaque case vide. C'est
d'elle que partent les acquisitions (sources à déposer) et l'examen par cœur.

Colonnes (comptes) :
- `temoins`, `originaux` ;
- `sceau_conserve` (originaux dont la notice signale un sceau) ;
- `vues_sceau` (photographies de sceau) et `sceaux_localises` (vues placées dans l'image entière) ;
- `types_douet` ;
- `legendes_lues` (formes normalisées distinctes trouvées dans la littérature) ;
- `passages_sigillaires`, `mentions_monogramme` (pages de littérature) ;
- `notices_monogramme` (témoins dont la notice décrit le monogramme) ;
- `textes_actes` (textes latins et traductions) ;
- `fiches_site` (trésors, effigies, articles rattachés) ;
- `biographie` (mots de la notice du souverain).

Sortie : research/knowledge/coverage_matrix.json (versionnée : comptes et identifiants seulement, aucun texte).
Usage : python -m karolin.knowledge.coverage_matrix
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge/karolin.db"
OUT = ROOT / "research/knowledge/coverage_matrix.json"
LOC = ROOT / "research/vision/seal_localization.jsonl"


def _has(con, t):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone() is not None


def build(db: Path = DB) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    one = lambda sql, *a: con.execute(sql, a).fetchone()[0]
    loc_ok = {}
    if LOC.exists():
        for r in map(json.loads, open(LOC)):
            if r["status"] in ("recadrage", "même_objet_autre_prise"):
                loc_ok[r["act_id"]] = loc_ok.get(r["act_id"], 0) + 1
    rows = []
    for s in con.execute("SELECT * FROM sovereign ORDER BY id"):
        sid, like = s["id"], f'%"{s["id"]}"%'
        wit = [r["id"] for r in con.execute("SELECT id FROM witness WHERE sovereign_id=?", (sid,))]
        c = {
            "id": sid, "nom": s["name"], "regne": s["reign"], "qualite": s["kind"],
            "temoins": len(wit),
            "originaux": one("SELECT count(*) FROM witness WHERE sovereign_id=? AND is_original=1", sid),
            "sceau_conserve": one("SELECT count(*) FROM witness WHERE sovereign_id=? AND is_original=1 AND seal_status IS NOT NULL "
                                  "AND lower(seal_status) NOT LIKE '%perdu%' AND lower(seal_status) NOT LIKE '%disparu%' "
                                  "AND lower(seal_status) NOT LIKE '%aucun%'", sid),
            "vues_sceau": one("SELECT count(*) FROM image i JOIN image_witness iw ON iw.image_id=i.id JOIN witness w ON w.id=iw.witness_id "
                              "WHERE w.sovereign_id=? AND i.view LIKE 'sceau%'", sid),
            "sceaux_localises": sum(loc_ok.get(w, 0) for w in wit),
            "types_douet": one("SELECT count(*) FROM seal_type WHERE sovereign_id=?", sid),
            "legendes_lues": one("SELECT count(DISTINCT normalized) FROM lit_legend_mention WHERE context_sovereigns LIKE ? "
                                 "AND doublon_de IS NULL", like) if _has(con, "lit_legend_mention") else 0,
            "passages_sigillaires": one("SELECT count(*) FROM lit_seal_passage WHERE sovereigns LIKE ? AND doublon_de IS NULL", like)
            if _has(con, "lit_seal_passage") else 0,
            "mentions_monogramme": one("SELECT count(*) FROM lit_monogram_mention WHERE sovereigns LIKE ? AND doublon_de IS NULL", like)
            if _has(con, "lit_monogram_mention") else 0,
            "notices_monogramme": one("SELECT count(*) FROM witness WHERE sovereign_id=? AND monogram IS NOT NULL AND trim(monogram)<>''", sid),
            "textes_actes": one("SELECT count(*) FROM act_text t JOIN witness w ON w.id=t.witness_id WHERE w.sovereign_id=?", sid)
            if _has(con, "act_text") else 0,
            "fiches_site": one("SELECT count(*) FROM site_entry WHERE sovereign_id=?", sid) if _has(con, "site_entry") else 0,
            "biographie": len((s["bio"] or "").split()),
        }
        gaps = []
        if c["temoins"] and not c["textes_actes"]:
            gaps.append("aucun texte d'acte (latin/traduction) dans la mémoire")
        if not c["types_douet"]:
            gaps.append("aucun type de sceau catalogué (Douët d'Arcq) ; Dalas 1991 non acquis")
        if c["sceau_conserve"] and not c["vues_sceau"]:
            gaps.append("sceau signalé conservé mais aucune photographie du sceau")
        if c["vues_sceau"] and not c["sceaux_localises"]:
            gaps.append("photographies de sceau non localisées dans l'image entière")
        if not c["legendes_lues"]:
            gaps.append("aucune légende lue dans la littérature")
        if not c["passages_sigillaires"]:
            gaps.append("aucun passage descriptif du sceau dans la littérature lue")
        if c["temoins"] and not c["mentions_monogramme"] and not c["notices_monogramme"]:
            gaps.append("monogramme non documenté")
        if c["biographie"] < 30:
            gaps.append("biographie absente ou très courte")
        c["lacunes"] = gaps
        rows.append(c)
    keys = [k for k in rows[0] if k not in ("id", "nom", "regne", "qualite", "lacunes")]
    tot = {k: sum(r[k] for r in rows) for k in keys}
    zero = {k: sum(1 for r in rows if not r[k]) for k in keys}
    out = {"souverains": len(rows), "totaux": tot, "souverains_a_zero": zero, "matrice": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    d = build()
    print(json.dumps({k: d[k] for k in ("souverains", "totaux", "souverains_a_zero")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
