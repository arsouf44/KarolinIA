"""Verse dans la mémoire les données du site Karolin que la construction n'exploitait pas encore.

Sources (instantané figé, jamais modifié) : `tresors.json` (trésors et objets royaux, dont les bagues et matrices
sigillaires, et les objets écartés avec leur motif), `portraits.json` (effigies), `souscriptions.json` (les 52
souscriptions du diplôme de Clovis II pour Saint-Denis, K 2 n° 3 : lecture latine, traduction, cadre dans le maître),
`articles.json` (articles de synthèse, biographies des souscripteurs `SOUSC_BIO`, fiches de personnes `PERS`, maires
du palais `MAIRES`, renvois `SOUSC_ACTS`, éditions de référence `EDITIONS`, corpus sigillaires `SEAL_PUBS`,
inventaires `INV_INV`).

Une seule table générique `site_entry` (genre, identifiant, souverain, acte, titre, texte intégral, JSON brut,
provenance) et son index plein texte `fts_site` : tout le texte du site est interrogeable et citable, sans schéma
propre à chaque rubrique. Les cadres des souscriptions deviennent des régions de `K-2-3/recto` quand cette vue existe.

Usage : python -m karolin.kb.site_extras [--db knowledge/karolin.db]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SNAP = ROOT / "data/sources/karolin_site/2026-12-06"
DB = ROOT / "knowledge/karolin.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS site_entry (
  id TEXT PRIMARY KEY, kind TEXT, key TEXT, sovereign_id TEXT, act_id TEXT, title TEXT, text TEXT,
  raw_json TEXT, provenance TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_site USING fts5(id UNINDEXED, kind UNINDEXED, title, text);
"""


def flatten(x, skip=("im", "f", "pb", "b", "w", "h", "box", "c")) -> list[str]:
    """Toutes les chaînes d'une structure, dans l'ordre, sans les champs techniques (images, tailles, cadres)."""
    out: list[str] = []
    if isinstance(x, str):
        s = x.strip()
        if s:
            out.append(s)
    elif isinstance(x, list):
        for y in x:
            out += flatten(y, skip)
    elif isinstance(x, dict):
        for k, y in x.items():
            if k not in skip:
                out += flatten(y, skip)
    return out


def entries(snap: Path = SNAP) -> list[dict]:
    J = lambda n: json.loads((snap / "json" / f"{n}.json").read_text(encoding="utf-8"))
    sid = f"karolin_site@{snap.name}"
    out = []

    def add(kind, key, title, obj, sovereign=None, act=None, text=None):
        out.append({"id": f"{kind}:{key}", "kind": kind, "key": str(key), "sovereign_id": sovereign, "act_id": act,
                    "title": title, "text": text if text is not None else "\n".join(flatten(obj)),
                    "raw_json": json.dumps(obj, ensure_ascii=False), "provenance": f"{sid}:{kind}"})

    t = J("tresors")
    for x in t["TRESORS"]:
        add("tresor", x["id"], x.get("titre"), x, x.get("k"))
    for i, x in enumerate(t.get("TRESORS_ECARTES") or []):
        title = x[0] if isinstance(x, list) else x.get("titre")
        add("tresor_ecarte", i, title, x, text="Objet écarté de la base : " + " — ".join(flatten(x)))
    p = J("portraits")
    for x in p["PORTRAITS"]:
        add("portrait", x["id"], x.get("titre"), x, x.get("k"))
    for i, x in enumerate(p.get("PORTRAITS_ECARTES") or []):
        title = x[0] if isinstance(x, list) else x.get("titre")
        add("portrait_ecarte", i, title, x, text="Effigie écartée de la base : " + " — ".join(flatten(x)))
    s = J("souscriptions")
    meta = s.get("SOUSC_META") or {}
    a = J("articles")
    bios = a.get("SOUSC_BIO") or {}
    for x in s["SOUSC"]:
        bio = bios.get(str(x["id"])) or {}
        txt = [f"{x.get('n')} — {x.get('r')}", f"{x.get('g')}", f"Lecture : {x.get('la')}", f"Traduction : {x.get('tr')}"]
        if x.get("no"):
            txt.append(f"Note : {x['no']}")
        txt += flatten(bio.get("t") or [])
        add("souscription", x["id"], f"Souscription {x['id']} : {x.get('n')}", {"souscription": x, "bio": bio},
            None, meta.get("act"), "\n".join(t for t in txt if t and t != "None"))
    for k, x in (a.get("ART") or {}).items():
        add("article", k, x.get("t"), x, x.get("k"), x.get("act"))
    for k, x in (a.get("PERS") or {}).items():
        add("personne", k, f"{x.get('n')}, {x.get('ep')}", x)
    for x in a.get("MAIRES") or []:
        add("maire_du_palais", x["id"], f"{x.get('n')} — {x.get('r')}", x)
    for k, x in (a.get("SOUSC_ACTS") or {}).items():
        add("souscripteur_ailleurs", k, f"Souscripteur {k} cité dans d'autres actes", x,
            text="\n".join(f"{act} : {why}" for act, why in x))
    for k, x in (a.get("EDITIONS") or {}).items():
        add("editions", k, f"Éditions de référence ({k})", x)
    add("corpus_sigillaires", "seal_pubs", "Corpus sigillaires de référence", a.get("SEAL_PUBS") or [])
    for k, x in (a.get("INV_INV") or {}).items():
        add("inventaire", k, f"Inventaire {k}", x)
    return out


def ingest(con: sqlite3.Connection, snap: Path = SNAP) -> dict:
    con.executescript(SCHEMA)
    rows = entries(snap)
    ids = [r["id"] for r in rows]
    con.execute("DELETE FROM fts_site")
    for r in rows:
        con.execute("INSERT OR REPLACE INTO site_entry VALUES (?,?,?,?,?,?,?,?,?)", (
            r["id"], r["kind"], r["key"], r["sovereign_id"], r["act_id"], r["title"], r["text"], r["raw_json"],
            r["provenance"]))
        con.execute("INSERT INTO fts_site VALUES (?,?,?,?)", (r["id"], r["kind"], r["title"], r["text"]))
    # cadres des souscriptions : régions de la vue entière du diplôme, si elle est connue de la mémoire
    s = json.loads((snap / "json" / "souscriptions.json").read_text(encoding="utf-8"))
    act = (s.get("SOUSC_META") or {}).get("act")
    nreg = 0
    has_region = con.execute("SELECT 1 FROM sqlite_master WHERE name='region'").fetchone()
    if act and has_region:
        parent = con.execute("SELECT id FROM image WHERE id=?", (f"{act}/recto",)).fetchone()
        if parent:
            for x in s["SOUSC"]:
                if x.get("box"):
                    x0, y0, x1, y1 = x["box"]
                    con.execute("INSERT OR REPLACE INTO region VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                        f"reg:souscription:{act}:{x['id']}", parent[0], x0, y0, x1, y1, "souscription",
                        f"{x.get('n')} : {x.get('la')}", x.get("f"), "catalogue (souscriptions.js)", None,
                        f"karolin_site@{snap.name}:souscriptions (cadre dans {s['SOUSC_META'].get('src')})"))
                    nreg += 1
    con.commit()
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    return {"entries": len(ids), "by_kind": kinds, "subscription_regions": nreg}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB))
    a = ap.parse_args(argv)
    con = sqlite3.connect(a.db)
    print(json.dumps(ingest(con), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
