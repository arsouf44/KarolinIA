"""Construction reproductible de la mémoire scientifique exacte (SQLite + FTS5).

Entrées : instantané du site Karolin (data/sources/karolin_site/<date>/json) et manifeste des
images (data/manifests/images.jsonl). Sortie : knowledge/karolin.db (non versionnée ; on la
reconstruit avec cette commande, ou on la récupère sur Hugging Face).

Usage : python -m karolin.kb.build [--snapshot …] [--db knowledge/karolin.db]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sqlite3
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[3] / "data" / "schemas" / "kb.sql"


def classify_tradition(tr: str | None, original_flag) -> str:
    """Classe normalisée de la tradition (cahier §9). Règles explicites, auditables."""
    t = (tr or "").lower()
    if not t:
        return "indetermine"
    if t.startswith("faux"):
        return "faux_medieval"
    if "pseudo-original" in t:
        return "pseudo_original"
    if "interpol" in t:
        return "original_interpole"
    if "vidimus" in t:
        return "vidimus"
    if "douteux" in t or "suspect" in t:
        return "original_suspect"
    if "inachev" in t:
        return "acte_inacheve"
    if "copie" in t:
        return "copie"
    if "fac-similé" in t or "facsimil" in t:
        return "fac_simile"
    if t.startswith("original"):
        return "original"
    return "indetermine"


def short_id(prefix: str, s: str) -> str:
    return f"{prefix}:{hashlib.sha1(s.encode('utf-8')).hexdigest()[:12]}"


def j(x) -> str | None:
    return None if x is None else json.dumps(x, ensure_ascii=False)


def txt(x) -> str | None:
    if x is None:
        return None
    if isinstance(x, list):
        return "\n".join(str(i) for i in x)
    return str(x)


def build(snapshot: Path, images_jsonl: Path, db_path: Path) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA.read_text())
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    snap_id = f"karolin_site@{snapshot.name}"
    man = json.loads((snapshot / "MANIFEST.json").read_text())
    con.execute("INSERT INTO source_snapshot VALUES (?,?,?,?,?,?,?)",
                (snap_id, "site", str(snapshot), man["site"], man["retrieved"],
                 man["files"]["data/actes.js"]["sha256"], "Instantané des données publiques Karolin"))
    J = lambda name: json.loads((snapshot / "json" / f"{name}.json").read_text())
    actes = J("actes")["ACTS_RAW"]
    sv = J("souverains")
    gen = J("genealogie").get("GEN", {})
    stats = {}

    # Souverains (rois) et reines
    bios = sv.get("BIOS") or {}
    best = sv.get("BEST_SEAL") or {}
    fmg = sv.get("FMG") or {}
    dyn = {k: v.get("n") for k, v in (sv.get("DYN") or {}).items()}
    n = 0
    for kind, lst in (("roi", sv.get("K") or []), ("reine", sv.get("Q") or [])):
        for k in lst:
            con.execute("INSERT OR REPLACE INTO sovereign VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                k["id"], k.get("n"), dyn.get(k.get("dyn"), k.get("dyn")), k.get("r"), k.get("b"),
                k.get("d"), k.get("sep"), kind, txt(k.get("txt") or bios.get(k["id"])),
                j(gen.get(k["id"])), fmg.get(k["id"]), best.get(k["id"]),
                f"{snap_id}:souverains.{'K' if kind == 'roi' else 'Q'}"))
            n += 1
    stats["sovereigns"] = n

    # Témoins, actes juridiques, liens, propositions éditoriales
    prop_n = 0
    for a in actes:
        wid = a["id"]
        prov = f"{snap_id}:actes[{wid}]"
        lid = f"act:{wid}"
        con.execute("INSERT INTO legal_act VALUES (?,?,?,?,?,?,?,?,?,?)", (
            lid, a.get("k"), a.get("d"), a.get("y") if a.get("y") != 9999 else None, a.get("l"),
            a.get("g"), a.get("ty"), a.get("na"), a.get("be"), prov))
        tclass = classify_tradition(a.get("tr"), a.get("o"))
        con.execute("INSERT INTO witness VALUES (" + ",".join("?" * 33) + ")", (
            wid, lid, a.get("c"), a.get("ae"), a.get("dp"), a.get("dpf"), a.get("k"), a.get("q"),
            a.get("t"), a.get("g"), a.get("d"), a.get("y") if a.get("y") != 9999 else None, a.get("l"),
            a.get("tr"), tclass, a.get("o"), a.get("su"), a.get("md"), a.get("dm"), a.get("se"),
            a.get("mo"), a.get("ty"), a.get("na"), a.get("be"), a.get("bi"), txt(a.get("n")),
            a.get("ch"), j(a.get("ta")), a.get("sv"), a.get("sa"), j(a.get("lk")), j(a), prov))
        con.execute("INSERT INTO fts_witness VALUES (?,?,?,?,?,?,?,?,?)", (
            wid, a.get("t"), a.get("g"), txt(a.get("n")), a.get("ch"), a.get("bi"), a.get("tr"),
            a.get("be"), a.get("l")))
        for link in a.get("lk") or []:
            if isinstance(link, list) and link:
                con.execute("INSERT OR IGNORE INTO external_link VALUES (?,?,?)",
                            (wid, link[0], link[1] if len(link) > 1 else None))
        # Propositions de type « information éditoriale » : ce que dit la notice, pas un fait vérifié.
        for pred, val in (("date", a.get("d")), ("lieu", a.get("l")), ("tradition", a.get("tr")),
                          ("support", a.get("su")), ("etat_sceau", a.get("se")),
                          ("auteur", a.get("k")), ("beneficiaire", a.get("be"))):
            if val in (None, ""):
                continue
            pid = short_id("prop", f"{wid}|{pred}|{val}")
            con.execute("INSERT OR IGNORE INTO proposition VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                pid, f"Selon la notice Karolin, {pred} de {wid} : {val}", "information_editoriale",
                "witness", wid, pred, str(val), None, "non_verifie", None, prov, "import", now, None))
            con.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?)",
                        (pid, "soutient", "witness", wid, f"champ:{pred}", None, f"karolin_notice:{wid}"))
            prop_n += 1
    stats["witnesses"] = len(actes)
    stats["editorial_propositions"] = prop_n

    # Images et régions issues du catalogue (recadrages avec boîte dans l'image parente)
    ni = nr = 0
    for line in images_jsonl.open():
        r = json.loads(line)
        f = r["files"]
        mf = r["master_format"]
        new_photo = con.execute("SELECT 1 FROM image WHERE id=?", (r["image_id"],)).fetchone() is None
        con.execute("INSERT OR IGNORE INTO image VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            r["image_id"], r["act_id"], r["order"], r["view"], r["width"], r["height"], mf,
            f[mf]["r2_key"] if mf else None, f[mf]["bytes"] if mf else None,
            f[mf]["md5"] if mf else None, (f.get("jpg") or {}).get("r2_key"),
            (f.get("png") or {}).get("r2_key"), r["source_cliche"], r["credit"], r["caption"],
            r["mark_kind"], r["transcription"], r["translation_note"], r["rights_class"],
            r["acquisition_status"], json.dumps(r, ensure_ascii=False)))
        con.execute("INSERT OR IGNORE INTO image_witness VALUES (?,?,?,?)",
                    (r["image_id"], r["act_id"], r["order"], r["view"]))
        if new_photo:
            con.execute("INSERT INTO fts_image VALUES (?,?,?,?,?)", (
                r["image_id"], r["caption"], r["transcription"], r["translation_note"], r["credit"]))
            ni += 1
        if r.get("crop_box_in_parent") and r.get("crop_parent_presumed"):
            x0, y0, x1, y1 = r["crop_box_in_parent"]
            rid = f"reg:{r['image_id']}"
            con.execute("INSERT OR REPLACE INTO region VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                rid, r["crop_parent_presumed"], x0, y0, x1, y1, r["mark_kind"] or r["view"],
                r["caption"], r["image_id"], "catalogue", None,
                f"{snap_id}:actes.im.box (parent présumé = recto, à vérifier par recalage)"))
            nr += 1
    stats["images_unique_photographs"] = ni
    stats["image_witness_links"] = con.execute("SELECT count(*) FROM image_witness").fetchone()[0]
    stats["regions"] = nr
    from karolin.vision.localize import to_regions   # sceaux localisés par recalage (research/vision)
    stats["regions_localisees"] = to_regions(con)
    from karolin.kb.site_extras import ingest as ingest_site_extras   # trésors, portraits, souscriptions, articles
    stats["site_extras"] = ingest_site_extras(con)
    from karolin.kb.act_texts import ingest as ingest_act_texts   # textes latins et traductions (archive du site)
    stats["act_texts"] = ingest_act_texts(con)

    # Douët d'Arcq
    dou = J("douet")["DOUET"]
    snap_d = f"{snap_id}:douet"
    for x in dou["notices"]:
        sid = f"douet:{x['num']}"
        con.execute("INSERT OR REPLACE INTO seal_type VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            sid, x.get("num"), x.get("k"), x.get("personne"), x.get("type"), x.get("annee"),
            x.get("forme_dim"), x.get("description"), x.get("legende"), x.get("page"),
            x.get("conservation"), x.get("note_douet"), json.dumps(x, ensure_ascii=False), snap_d))
        con.execute("INSERT INTO fts_seal_type VALUES (?,?,?,?,?,?)", (
            sid, x.get("personne"), x.get("type"), x.get("description"), x.get("legende"),
            x.get("note_douet")))
    stats["seal_types_douet"] = len(dou["notices"])
    from karolin.kb.corrections import apply as apply_corrections   # corrections argumentées (data/corrections)
    stats["corrections"] = apply_corrections(con)

    # Bibliographie
    bib = J("biblio")["BIB"]
    nb = 0
    for group, items in bib.items():
        for b in items:
            key = b.get("u") or (b.get("t", "") + "|" + str(b.get("y")))
            pid = short_id("pub", key)
            cur = con.execute("INSERT OR IGNORE INTO publication VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                pid, b.get("t"), b.get("a"), b.get("y"), b.get("s"), b.get("u"), b.get("c"),
                txt(b.get("p")), "localisé", "?", json.dumps(b, ensure_ascii=False), f"{snap_id}:biblio"))
            if cur.rowcount:
                con.execute("INSERT INTO fts_publication VALUES (?,?,?,?)",
                            (pid, b.get("t"), b.get("a"), b.get("s")))
            for k in b.get("k") or []:
                con.execute("INSERT OR IGNORE INTO publication_sovereign VALUES (?,?)", (pid, k))
            nb += 1
    stats["publications"] = nb
    stats["publications_unique"] = con.execute("SELECT count(*) FROM publication").fetchone()[0]
    stats.update(load_literature(con, Path(__file__).resolve().parents[3]))
    stats.update(load_edition_acts(con, Path(__file__).resolve().parents[3]))
    con.commit()
    stats["db_bytes"] = db_path.stat().st_size
    con.close()
    return stats


def load_edition_acts(con, root: Path) -> dict:
    """Actes extraits des éditions (data/acts/acts.jsonl, produit par karolin.acts.extract sur une base
    précédente) et liens aux témoins (cote imprimée dans l'en-tête : « forte » ; alignement sur
    métadonnées, research/acts/act_witness_links.jsonl : « probable »). Un acte dont la publication
    n'a plus de pages en base est ignoré (extraction périmée)."""
    st = {"edition_acts": 0, "edition_act_links": 0, "edition_acts_skipped_stale": 0}
    path = root / "data" / "acts" / "acts.jsonl"
    if not path.exists():
        return st
    have = {r[0] for r in con.execute("SELECT DISTINCT publication_id FROM literature_page")}
    loaded = set()
    for line in path.open(encoding="utf-8"):
        a = json.loads(line)
        if a["publication_id"] not in have:
            st["edition_acts_skipped_stale"] += 1
            continue
        con.execute("INSERT INTO edition_act VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            a["id"], a["publication_id"], a["seq"], a.get("number"), a.get("number_value"), a.get("number_check"),
            a["page_start"], a["label_start"], a["page_end"], a["label_end"], a.get("intitulatio"), a.get("place"),
            a.get("dating"), a.get("recognition"), a.get("header"), a.get("apparatus"), a["text"], a["chars"],
            a["sha256"], a.get("end_by"), int(bool(a.get("has_invocation"))),
            json.dumps(a.get("quality"), ensure_ascii=False), "karolin.acts.extract"))
        con.execute("INSERT INTO fts_edition_act VALUES (?,?,?,?,?)",
                    (a["id"], a.get("intitulatio"), a.get("dating"), a.get("recognition"), a["text"]))
        loaded.add(a["id"])
        st["edition_acts"] += 1
        for w in a.get("witness_links") or []:
            lid = (con.execute("SELECT legal_act_id FROM witness WHERE id=?", (w["witness_id"],)).fetchone() or [None])[0]
            con.execute("INSERT INTO edition_act_link VALUES (?,?,?,?,?,?,?)", (
                a["id"], lid, w["witness_id"], "forte (cote imprimée)" if w["strength"] == "forte" else "faible (cote dans le texte)",
                None, json.dumps({"cote": w.get("shelfmark"), "zone": w.get("zone"), "ambiguous": w.get("ambiguous")},
                                 ensure_ascii=False), "karolin.acts.extract"))
            st["edition_act_links"] += 1
    lp = root / "research" / "acts" / "act_witness_links.jsonl"
    if lp.exists():
        for line in lp.open(encoding="utf-8"):
            l = json.loads(line)
            if l["act_id"] not in loaded:
                continue
            for wid in l["witness_ids"] or [None]:
                con.execute("INSERT INTO edition_act_link VALUES (?,?,?,?,?,?,?)", (
                    l["act_id"], l["legal_act_id"], wid, l["strength"], l["score"],
                    json.dumps(l["evidence"], ensure_ascii=False), "karolin.acts.align"))
                st["edition_act_links"] += 1
    return st


def reload_edition_acts(db: Path | None = None) -> dict:
    """Recharge seulement les actes des éditions (après une nouvelle extraction), sans reconstruire la base."""
    root = Path(__file__).resolve().parents[3]
    con = sqlite3.connect(db or root / "knowledge" / "karolin.db")
    con.execute("DELETE FROM edition_act_link")
    con.execute("DELETE FROM fts_edition_act")
    con.execute("DELETE FROM edition_act")
    st = load_edition_acts(con, root)
    con.commit()
    con.close()
    return st


RANK = {"texte extrait": 4, "acquis": 3}


def _rank(status: str) -> int:
    for k, v in RANK.items():
        if status.startswith(k):
            return v
    if status.startswith("localisé"):
        return 2
    if status.startswith("mis à l'écart"):
        return 1
    return 0


def load_literature(con, root: Path) -> dict:
    """Statuts de couverture et texte intégral acquis (research/bibliography/coverage_*.jsonl).

    Une publication peut figurer dans plusieurs registres (ex. article Persée retrouvé dans un
    volume d'Internet Archive) : le meilleur statut l'emporte, et le texte vient du premier
    registre (ordre alphabétique) qui l'a extrait. Les publications découvertes hors de la
    bibliographie Karolin (champ `publication`) sont ajoutées à la table `publication`.
    """
    st = {"literature_pubs_with_text": 0, "literature_pages": 0, "literature_pubs_added": 0}
    best: dict[str, tuple[int, dict, str]] = {}
    for cov in sorted((root / "research" / "bibliography").glob("coverage_*.jsonl")):
        src = cov.stem.split("_", 1)[1]                      # hal, persee, ia, iavol, core, openalex…
        for line in cov.open(encoding="utf-8"):
            r = json.loads(line)
            pub = r.get("publication")
            if pub and not con.execute("SELECT 1 FROM publication WHERE id=?", (r["pub_id"],)).fetchone():
                con.execute("INSERT INTO publication VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                    r["pub_id"], pub.get("title"), pub.get("authors"), pub.get("year"), pub.get("venue"),
                    pub.get("url"), pub.get("category"), pub.get("pages"), r["status"],
                    json.dumps(r["rights"], ensure_ascii=False), json.dumps(pub, ensure_ascii=False), f"literature:{src}"))
                con.execute("INSERT INTO fts_publication VALUES (?,?,?,?)",
                            (r["pub_id"], pub.get("title"), pub.get("authors"), pub.get("venue")))
                st["literature_pubs_added"] += 1
            k = _rank(r["status"])
            if r["pub_id"] not in best or k > best[r["pub_id"]][0]:
                best[r["pub_id"]] = (k, r, src)
    for pid, (k, r, src) in best.items():
        con.execute("UPDATE publication SET access_status=?, rights=? WHERE id=?",
                    (r["status"], json.dumps(r["rights"], ensure_ascii=False), pid))
        if r["status"] != "texte extrait":
            continue
        key = r.get("hal_id") or r.get("doc_id") or pid
        pages = (root / r["pages_path"]) if r.get("pages_path") else root / "data" / "literature" / src / f"{key}.pages.jsonl"
        if not pages.exists() or con.execute("SELECT 1 FROM literature_page WHERE publication_id=? LIMIT 1", (pid,)).fetchone():
            continue
        for pl in pages.open(encoding="utf-8"):
            p = json.loads(pl)
            con.execute("INSERT INTO literature_page VALUES (?,?,?,?,?,?)",
                        (pid, p["page"], p["text"], f"{src}:{key}", r.get("sha256"), p.get("label")))
            con.execute("INSERT INTO fts_literature VALUES (?,?,?)", (pid, p["page"], p["text"]))
            st["literature_pages"] += 1
        st["literature_pubs_with_text"] += 1
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data/sources/karolin_site/2026-12-06")
    ap.add_argument("--images", default="data/manifests/images.jsonl")
    ap.add_argument("--db", default="knowledge/karolin.db")
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.snapshot), Path(a.images), Path(a.db)), indent=1))


if __name__ == "__main__":
    main()
