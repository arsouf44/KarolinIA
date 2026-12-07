"""Construit `knowledge/ontology/ontology.json` depuis le schéma RÉEL de la mémoire exacte (lecture seule).

Rien n'est inventé : les types d'entités sont les tables de `knowledge/karolin.db` (hors index FTS), avec leurs
colonnes, leur clé et leur nombre de lignes ; les relations sont les clés étrangères déclarées, plus les
rattachements par colonne effectivement utilisés par le code (`publication_id`, `sovereign_id`…) quand la clé
étrangère n'est pas déclarée ; les types épistémiques sont ceux du vérificateur.

Usage : PYTHONPATH=src python knowledge/ontology/build_ontology.py
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "knowledge" / "karolin.db"
OUT = Path(__file__).resolve().parent / "ontology.json"
# rattachements par colonne sans clé étrangère déclarée : (table, colonne) → table cible
IMPLICIT = {("witness", "sovereign_id"): "sovereign", ("witness", "queen_id"): "sovereign",
            ("publication_sovereign", "sovereign_id"): "sovereign", ("seal_type", "sovereign_id"): "sovereign"}
EPISTEMIC = {
    "observation_directe": "observation faite sur une image ; V8 exige une région",
    "information_editoriale": "ce que dit une notice, une édition ou un catalogue",
    "information_archivistique": "ce que dit un instrument d'archives (cote, inventaire)",
    "resultat_experimental": "sortie mesurée d'une expérience ; V8 exige un journal d'expérience",
    "fait_documente": "fait établi par des sources ; V8 exige une source primaire ou une édition, V6 deux sources indépendantes",
    "interpretation_historiographique": "thèse d'un auteur ; V8 exige une publication",
    "inference": "déduction à partir de propositions validées",
    "hypothese": "jamais présentée comme validée",
    "reconstruction": "jamais présentée comme validée",
    "inconnu": "jamais présentée comme validée",
}


def build() -> dict:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                                        "AND name NOT LIKE 'fts_%' AND name NOT LIKE '%_data' AND name NOT LIKE '%_idx' "
                                        "AND name NOT LIKE '%_docsize' AND name NOT LIKE '%_config' AND name NOT LIKE '%_content' "
                                        "ORDER BY name")]
    entities, relations = {}, []
    for t in tables:
        cols = con.execute(f"PRAGMA table_info({t})").fetchall()
        colnames = [c[1] for c in cols]
        entities[t] = {"colonnes": colnames, "cle": [c[1] for c in cols if c[5]] or None,
                       "lignes": con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]}
        for f in con.execute(f"PRAGMA foreign_key_list({t})").fetchall():
            relations.append({"de": t, "colonne": f[3], "vers": f[2], "cle_cible": f[4], "source": "clé étrangère déclarée"})
        for c in colnames:
            target = IMPLICIT.get((t, c))
            if target is None and c == "publication_id" and t.startswith("lit_"):
                target = "publication"
            if target and target in tables and not any(r["de"] == t and r["colonne"] == c for r in relations):
                relations.append({"de": t, "colonne": c, "vers": target, "cle_cible": "id",
                                  "source": "rattachement par colonne utilisé par le code (clé non déclarée)"})
    return {"version": 1, "genere_par": "knowledge/ontology/build_ontology.py", "base": "knowledge/karolin.db",
            "types_entites": entities, "relations": relations, "types_epistemiques": EPISTEMIC,
            "limites": ["ontologie dérivée du schéma : pas encore de types diplomatiques fins (parties du discours, offices, "
                        "matrices, empreintes, personnes) ; voir registers/REQUIREMENTS_MATRIX.md §7.6",
                        "proposition_dependency est vide : la propagation des retraits n'est pas encore alimentée"]}


if __name__ == "__main__":
    o = build()
    OUT.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(o['types_entites'])} types d'entités, {len(o['relations'])} relations → {OUT}")
