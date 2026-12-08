"""API scientifique de KAROLIN UNIVERSALIS (fonctions pures, résultats structurés et auditables).

Utilisée par la CLI (`karolin …`) et par le serveur MCP (integration/mcp_server.py).
Chaque résultat indique ses sources (provenance) et son statut épistémique ; les capacités non
encore disponibles répondent explicitement « indisponible » au lieu d'improviser.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = Path(os.environ.get("KAROLIN_DB", ROOT / "knowledge" / "karolin.db"))
INDEX_DIR = Path(os.environ.get("KAROLIN_INDEX", ROOT / "knowledge" / "index"))
R2_PUBLIC = "https://pub-1bea0ff585394d3992343619046b13c4.r2.dev/"


@lru_cache(maxsize=1)
def _con():
    if not DB.exists():
        raise FileNotFoundError(f"Mémoire absente : {DB}. Reconstruire avec `python -m karolin.kb.build`.")
    con = sqlite3.connect(DB, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _rows(sql, args=()):
    return [dict(r) for r in _con().execute(sql, args)]


def _fts_query(q: str) -> str:
    """Requête FTS5 sûre : termes entre guillemets, opérateurs OR/AND/NOT et préfixes* conservés."""
    toks = re.findall(r'"[^"]+"|\S+', q or "")
    out = []
    for t in toks:
        if t.upper() in ("OR", "AND", "NOT"):
            out.append(t.upper())
        elif t.startswith('"'):
            out.append(t)
        else:
            star = t.endswith("*")
            core = re.sub(r'["()^:]', "", t.rstrip("*"))
            if core:
                out.append(f'"{core}"' + ("*" if star else ""))
    return " ".join(out)


# --------------------------------------------------------------------------- recherche d'actes
def search_witnesses(query: str | None = None, sovereign: str | None = None, year_from: int | None = None,
                     year_to: int | None = None, tradition_class: str | None = None,
                     seal_status: str | None = None, act_type: str | None = None,
                     has_images: bool | None = None, limit: int = 50, exhaustive: bool = False) -> dict:
    """Recherche structurée et lexicale ; `exhaustive=True` renvoie TOUS les résultats (pas de top-k)."""
    where, args = [], []
    if query:
        where.append("w.id IN (SELECT id FROM fts_witness WHERE fts_witness MATCH ?)")
        args.append(_fts_query(query))
    for col, val in (("w.sovereign_id", sovereign), ("w.tradition_class", tradition_class),
                     ("w.seal_status", seal_status), ("w.act_type", act_type)):
        if val:
            where.append(f"{col} = ?"); args.append(val)
    if year_from is not None:
        where.append("w.year >= ?"); args.append(year_from)
    if year_to is not None:
        where.append("w.year <= ?"); args.append(year_to)
    if has_images is not None:
        where.append(("" if has_images else "NOT ") + "EXISTS (SELECT 1 FROM image_witness iw WHERE iw.witness_id = w.id)")
    sql_w = (" WHERE " + " AND ".join(where)) if where else ""
    total = _con().execute(f"SELECT count(*) FROM witness w{sql_w}", args).fetchone()[0]
    lim = "" if exhaustive else f" LIMIT {int(limit)}"
    rows = _rows(f"""SELECT w.id, w.shelfmark, w.sovereign_id, w.year, w.date_text, w.place, w.title,
                            w.tradition_class, w.seal_status, w.act_type, w.beneficiary,
                            (SELECT count(*) FROM image_witness iw WHERE iw.witness_id=w.id) n_images
                     FROM witness w{sql_w} ORDER BY w.year, w.id{lim}""", args)
    return {"total": total, "returned": len(rows), "exhaustive": exhaustive or total <= len(rows),
            "provenance": "mémoire exacte (notices Karolin, instantané versionné)", "results": rows}


def get_witness(witness_id: str) -> dict:
    """Dossier intégral d'un témoin : notice, acte juridique, images (repères), régions, propositions."""
    w = _rows("SELECT * FROM witness WHERE id = ?", (witness_id,))
    if not w:
        return {"error": f"témoin inconnu : {witness_id}", "status": "absent_de_la_memoire"}
    w = w[0]
    raw = json.loads(w.pop("raw_json"))
    imgs = _rows("""SELECT i.*, iw.view AS view_for_witness FROM image_witness iw JOIN image i ON i.id = iw.image_id
                     WHERE iw.witness_id = ? ORDER BY iw.ord""", (witness_id,))
    for i in imgs:
        i.pop("raw_json", None)
        i["url_master"] = (R2_PUBLIC + i["master_key"]) if i.get("master_key") else None
        i["regions"] = _rows("SELECT * FROM region WHERE image_id = ?", (i["id"],))
    props = _rows("""SELECT id, statement, kind, predicate, value, status, provenance
                     FROM proposition WHERE subject_type='witness' AND subject_id=?""", (witness_id,))
    sov = _rows("SELECT id, name, dynasty, reign FROM sovereign WHERE id = ?", (w.get("sovereign_id"),))
    seal_types = _rows("SELECT id, num, type, years, legend FROM seal_type WHERE sovereign_id = ?",
                       (w.get("sovereign_id"),)) if w.get("sovereign_id") else []
    links = _rows("SELECT url, label FROM external_link WHERE witness_id = ?", (witness_id,))
    ed_acts = _edition_acts_for(witness_id, w.get("legal_act_id"))
    site_text = _rows("SELECT latin, french, edition, edition_url, state, remarks, provenance FROM act_text "
                      "WHERE witness_id = ?", (witness_id,)) if _has_table("act_text") else []
    return {"witness": w, "legal_act": _rows("SELECT * FROM legal_act WHERE id = ?", (w["legal_act_id"],)),
            "edition_texts": ed_acts,
            "texte_latin_et_traduction": site_text[0] if site_text else None,
            "sovereign": sov[0] if sov else None, "images": imgs, "editorial_propositions": props,
            "seal_types_of_sovereign_douet": seal_types, "external_links": links,
            "unexamined": {"regions_without_observation": "toutes les régions hors recadrages catalogués",
                           "note": "aucune observation visuelle directe n'a encore été enregistrée pour ce témoin"
                           if not any(i["regions"] for i in imgs) else None},
            "raw_notice_fields": sorted(raw.keys())}


# --------------------------------------------------------------------------- actes des éditions (texte intégral)
def _has_table(name: str) -> bool:
    return bool(_con().execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone())


def _edition_acts_for(witness_id: str, legal_act_id: str | None) -> list[dict]:
    if not _has_table("edition_act_link"):
        return []
    rows = _rows("""SELECT DISTINCT l.act_id, l.strength, l.score, l.evidence_json, e.publication_id, p.title AS publication_title,
                           e.number, e.label_start, e.chars
                    FROM edition_act_link l JOIN edition_act e ON e.id = l.act_id
                    LEFT JOIN publication p ON p.id = e.publication_id
                    WHERE l.witness_id = ? OR (l.legal_act_id IS NOT NULL AND l.legal_act_id = ?)""",
                 (witness_id, legal_act_id))
    for r in rows:
        r["evidence"] = json.loads(r.pop("evidence_json") or "null")
        r["note"] = ("lien probable sur métadonnées (année, souverain, recoupements) : à vérifier par lecture"
                     if r["strength"].startswith("probable") else "cote imprimée dans l'en-tête de l'éditeur")
    return rows


def search_edition_acts(query: str | None = None, publication: str | None = None, linked_only: bool = False,
                        limit: int = 50, exhaustive: bool = False) -> dict:
    """Recherche dans le TEXTE des actes extraits un par un des éditions (FTS5 sur texte, intitulation,
    date, recognition). Chaque résultat donne l'édition, la page, le numéro (avec son contrôle de
    séquence) et les indicateurs de qualité de l'extraction."""
    if not _has_table("edition_act"):
        return {"status": "indisponible", "reason": "actes non extraits : python -m karolin.acts.extract puis reconstruire la mémoire"}
    where, args = [], []
    if query:
        where.append("e.id IN (SELECT id FROM fts_edition_act WHERE fts_edition_act MATCH ?)")
        args.append(_fts_query(query))
    if publication:
        where.append("e.publication_id = ?"); args.append(publication)
    if linked_only:
        where.append("EXISTS (SELECT 1 FROM edition_act_link l WHERE l.act_id = e.id)")
    sql_w = (" WHERE " + " AND ".join(where)) if where else ""
    total = _con().execute(f"SELECT count(*) FROM edition_act e{sql_w}", args).fetchone()[0]
    lim = "" if exhaustive else f" LIMIT {int(limit)}"
    rows = _rows(f"""SELECT e.id, e.publication_id, p.title AS publication_title, e.seq, e.number, e.number_value,
                            e.number_check, e.label_start, e.label_end, e.intitulatio, e.place, e.dating, e.chars,
                            e.quality_json, substr(e.text, 1, 240) AS incipit,
                            (SELECT count(*) FROM edition_act_link l WHERE l.act_id = e.id) AS n_links
                     FROM edition_act e LEFT JOIN publication p ON p.id = e.publication_id{sql_w}
                     ORDER BY e.publication_id, e.seq{lim}""", args)
    for r in rows:
        r["quality"] = json.loads(r.pop("quality_json") or "null")
    n_ed = _con().execute("SELECT count(DISTINCT publication_id) FROM edition_act").fetchone()[0]
    return {"total": total, "returned": len(rows), "exhaustive": exhaustive or total <= len(rows),
            "scope": f"actes extraits automatiquement de {n_ed} éditions en mémoire (segmentation évaluée sur "
                     "échantillon : evaluation/acts/) ; un acte absent ici peut exister dans une édition non acquise "
                     "ou mal segmentée",
            "provenance": "karolin.acts.extract (texte OCR des éditions, non corrigé)", "results": rows}


def get_edition_act(act_id: str) -> dict:
    """Texte intégral d'un acte extrait, avec en-tête de l'éditeur, apparat, champs repérés, liens aux témoins."""
    if not _has_table("edition_act"):
        return {"status": "indisponible", "reason": "actes non extraits"}
    r = _rows("""SELECT e.*, p.title AS publication_title, p.year AS publication_year FROM edition_act e
                 LEFT JOIN publication p ON p.id = e.publication_id WHERE e.id = ?""", (act_id,))
    if not r:
        return {"error": f"acte inconnu : {act_id}", "status": "absent_de_la_memoire"}
    a = r[0]
    a["quality"] = json.loads(a.pop("quality_json") or "null")
    links = _rows("SELECT legal_act_id, witness_id, strength, score, evidence_json, provenance FROM edition_act_link WHERE act_id = ?",
                  (act_id,))
    for l in links:
        l["evidence"] = json.loads(l.pop("evidence_json") or "null")
    a["witness_links"] = links
    from karolin.acts.formulae import segment
    a["diplomatic_parts"] = [dict(p, excerpt=a["text"][p["start"]:p["start"] + 160]) for p in segment(a["text"])]
    a["diplomatic_parts_method"] = ("signaux formulaires déterministes ; préambule et exposé délimités par position, "
                                    "partie absente = signal non trouvé (pas une absence établie)")
    a["epistemic_status"] = ("texte d'édition (transcription de l'éditeur, OCR non corrigé) ; les champs repérés "
                             "(intitulation, date, recognition, lieu) sont des extraits du texte, non des interprétations")
    return a


# --------------------------------------------------------------------------- littérature et sceaux
def search_literature(query: str | None = None, sovereign: str | None = None, category: str | None = None,
                      limit: int = 50, exhaustive: bool = False) -> dict:
    where, args = [], []
    if query:
        where.append("p.id IN (SELECT id FROM fts_publication WHERE fts_publication MATCH ?)")
        args.append(_fts_query(query))
    if sovereign:
        where.append("p.id IN (SELECT publication_id FROM publication_sovereign WHERE sovereign_id = ?)")
        args.append(sovereign)
    if category:
        where.append("p.category = ?"); args.append(category)
    sql_w = (" WHERE " + " AND ".join(where)) if where else ""
    total = _con().execute(f"SELECT count(*) FROM publication p{sql_w}", args).fetchone()[0]
    lim = "" if exhaustive else f" LIMIT {int(limit)}"
    rows = _rows(f"""SELECT id, title, authors, year, venue, url, category, access_status, rights
                     FROM publication p{sql_w} ORDER BY year{lim}""", args)
    return {"total": total, "returned": len(rows), "results": rows,
            "warning": "statut d'accès « localisé » = notice seulement ; aucun texte intégral lu pour ces entrées"
            if any(r["access_status"] == "localisé" for r in rows) else None}


def search_fulltext(query: str, publication: str | None = None, sovereign: str | None = None,
                    limit: int = 50, exhaustive: bool = False) -> dict:
    """Recherche dans le TEXTE INTÉGRAL acquis légalement (page par page) ; renvoie page et extrait.

    Le total couvre toutes les pages correspondantes ; la portée (nombre de publications dont le
    texte a été acquis sur le total localisé) est toujours indiquée : une absence de résultat ne
    vaut que pour le texte acquis.
    """
    where, args = ["fts_literature MATCH ?"], [_fts_query(query)]
    if publication:
        where.append("f.publication_id = ?"); args.append(publication)
    if sovereign:
        where.append("f.publication_id IN (SELECT publication_id FROM publication_sovereign WHERE sovereign_id = ?)")
        args.append(sovereign)
    sql_w = " WHERE " + " AND ".join(where)
    con = _con()
    total = con.execute(f"SELECT count(*) FROM fts_literature f{sql_w}", args).fetchone()[0]
    lim = "" if exhaustive else f" LIMIT {int(limit)}"
    rows = _rows(f"""SELECT f.publication_id, f.page, (SELECT label FROM literature_page lp WHERE lp.publication_id=f.publication_id AND lp.page=f.page) AS page_imprimee, snippet(fts_literature, 2, '[', ']', ' … ', 24) AS extrait,
                            p.title, p.authors, p.year, p.url, p.rights
                     FROM fts_literature f JOIN publication p ON p.id = f.publication_id{sql_w}
                     ORDER BY p.year, f.publication_id, f.page{lim}""", args)
    with_text = con.execute("SELECT count(DISTINCT publication_id) FROM literature_page").fetchone()[0]
    located = con.execute("SELECT count(*) FROM publication").fetchone()[0]
    return {"total_pages": total, "returned": len(rows), "results": rows,
            "scope": {"publications_texte_acquis": with_text, "publications_localisees": located},
            "note": "page = rang dans le PDF (pas la pagination imprimée) ; texte issu de la couche texte du PDF"}


def seal_types(sovereign: str | None = None, query: str | None = None) -> dict:
    where, args = [], []
    if sovereign:
        where.append("sovereign_id = ?"); args.append(sovereign)
    if query:
        where.append("id IN (SELECT id FROM fts_seal_type WHERE fts_seal_type MATCH ?)"); args.append(_fts_query(query))
    sql_w = (" WHERE " + " AND ".join(where)) if where else ""
    rows = _rows(f"SELECT id,num,sovereign_id,person,type,years,form_dim,description,legend,page,conservation,note "
                 f"FROM seal_type{sql_w} ORDER BY num", args)
    return {"source": "L. Douët d'Arcq, Collection de sceaux, t. I (1863)", "total": len(rows), "results": rows}


# --------------------------------------------------------------------------- chronologie, statistiques
def chronology(sovereign: str | None = None, query: str | None = None, originals_only: bool = False) -> dict:
    r = search_witnesses(query=query, sovereign=sovereign, exhaustive=True,
                         tradition_class="original" if originals_only else None)
    dated = [x for x in r["results"] if x["year"]]
    return {"total": r["total"], "dated": len(dated), "undated": r["total"] - len(dated),
            "span": [dated[0]["year"], dated[-1]["year"]] if dated else None,
            "events": [{"year": x["year"], "date": x["date_text"], "witness": x["id"], "shelfmark": x["shelfmark"],
                        "title": x["title"], "tradition": x["tradition_class"], "seal": x["seal_status"]} for x in dated]}


def statistics(group_by: str = "sovereign_id", field: str = "seal_status", originals_only: bool = True) -> dict:
    allowed = {"sovereign_id", "act_type", "tradition_class", "seal_status", "support", "depository"}
    if group_by not in allowed or field not in allowed:
        return {"error": f"champs autorisés : {sorted(allowed)}"}
    cond = "WHERE tradition_class='original'" if originals_only else ""
    rows = _rows(f"SELECT {group_by} g, {field} f, count(*) n FROM witness {cond} GROUP BY 1,2 ORDER BY 1,3 DESC")
    table = {}
    for r in rows:
        table.setdefault(r["g"] or "(non renseigné)", {})[r["f"] or "(non renseigné)"] = r["n"]
    return {"group_by": group_by, "field": field, "originals_only": originals_only, "table": table,
            "caveat": "comptes sur le corpus Karolin, non sur la totalité des actes conservés (biais de sélection)"}


def find_counterexamples(claim_field: str, claim_value: str, sovereign: str | None = None,
                         year_from: int | None = None, year_to: int | None = None) -> dict:
    """Ex. « tous les originaux de Louis VII ont un sceau conservé » → témoins qui ne vérifient pas."""
    allowed = {"seal_status", "support", "act_type", "tradition_class"}
    if claim_field not in allowed:
        return {"error": f"champs autorisés : {sorted(allowed)}"}
    r = search_witnesses(sovereign=sovereign, year_from=year_from, year_to=year_to, exhaustive=True)
    ids = [x["id"] for x in r["results"]]
    if not ids:
        return {"population": 0, "counterexamples": []}
    q = ",".join("?" * len(ids))
    rows = _rows(f"SELECT id, shelfmark, year, {claim_field} v FROM witness WHERE id IN ({q}) "
                 f"AND ({claim_field} IS NULL OR {claim_field} != ?)", ids + [claim_value])
    return {"population": len(ids), "n_counterexamples": len(rows), "counterexamples": rows,
            "note": "les valeurs nulles (non renseignées) sont comptées comme non vérifiantes : à examiner"}


# --------------------------------------------------------------------------- vérification
def verify_proposition(proposition: dict) -> dict:
    from karolin.epistemic.verifier import Verifier
    return Verifier(str(DB)).verify(proposition).to_dict()


def coverage() -> dict:
    c = _con()
    q = lambda s: c.execute(s).fetchone()[0]
    return {
        "witnesses": q("SELECT count(*) FROM witness"),
        "witnesses_le_1364": q("SELECT count(*) FROM witness WHERE year <= 1364"),
        "witnesses_with_images": q("SELECT count(DISTINCT witness_id) FROM image_witness"),
        "unique_photographs": q("SELECT count(*) FROM image"),
        "image_witness_links": q("SELECT count(*) FROM image_witness"),
        "images_available": q("SELECT count(*) FROM image WHERE acquisition_status='available_r2'"),
        "regions": q("SELECT count(*) FROM region"),
        "direct_observations": q("SELECT count(*) FROM proposition WHERE kind='observation_directe'"),
        "editorial_propositions": q("SELECT count(*) FROM proposition WHERE kind='information_editoriale'"),
        "publications_localised": q("SELECT count(*) FROM publication"),
        "publications_full_text_read": q("SELECT count(*) FROM publication WHERE access_status IN ('lu intégralement','analysé','vérifié')"),
        "seal_types_douet": q("SELECT count(*) FROM seal_type"),
        "literature_publications_with_text": q("SELECT count(DISTINCT publication_id) FROM literature_page"),
        "literature_pages": q("SELECT count(*) FROM literature_page"),
        "dossiers": [d["id"] for d in list_dossiers()["dossiers"]],
        "gaps": ["texte des actes : par les éditions acquises (OCR des éditions anciennes) ; HTR (Kraken CATMuS) évalué sur "
                 "CATMuS seulement, pas encore appliqué ni mesuré sur les photographies des originaux du corpus",
                 "littérature : textes acquis pour une partie des notices localisées (voir literature_* et access_status)",
                 "observations visuelles localisées : non encore produites hors recadrages catalogués"],
    }


# --------------------------------------------------------------------------- moteur explicatif (R1)
DOSSIERS = Path(__file__).resolve().parents[2] / "research" / "dossiers"


def build_dossier(spec: dict, save: bool = False) -> dict:
    """Exécute le moteur explicatif sur une spécification (voir research/dossiers/specs/*.json).
    save=False : résultat renvoyé sans être écrit ; save=True : nouvelle version versionnée."""
    import tempfile
    from karolin.engine import dossier as E
    base = DOSSIERS if save else Path(tempfile.mkdtemp())
    out_dir = base / spec["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    d = E.build(spec, str(DB), out_dir)
    if save:
        (out_dir / f"v{d['version']}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
        (out_dir / f"v{d['version']}.md").write_text(E.to_markdown(d))
    return {"saved": save, "id": d["id"], "version": d["version"], "counts": d["counts"],
            "conclusion": d["conclusion"], "hypotheses": d["hypotheses"], "tests": d["tests"],
            "facts": d["facts"], "historiography": d["historiography"][:40], "leads": d["leads"]}


def list_dossiers() -> dict:
    out = []
    for p in sorted(DOSSIERS.glob("*/v*.json")):
        out.append({"id": p.parent.name, "version": int(p.stem[1:]), "path": str(p.relative_to(DOSSIERS.parents[1]))})
    return {"dossiers": out, "specs": sorted(x.stem for x in (DOSSIERS / "specs").glob("*.json"))}


def get_dossier(dossier_id: str, version: int = 0) -> dict:
    vs = sorted((DOSSIERS / dossier_id).glob("v*.json"), key=lambda p: int(p.stem[1:]))
    if not vs:
        return {"error": f"dossier inconnu : {dossier_id}"}
    p = vs[-1] if not version else DOSSIERS / dossier_id / f"v{version}.json"
    return json.loads(p.read_text()) if p.exists() else {"error": f"version absente : {p.name}"}


# --------------------------------------------------------------------------- vision (index pré-calculés)
@lru_cache(maxsize=4)
def _load_index(model_key: str):
    import numpy as np
    d = INDEX_DIR / model_key
    if not (d / "emb.npy").exists():
        return None
    X = np.load(d / "emb.npy").astype("float32")
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    ids = json.loads((d / "ids.json").read_text())
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    ref = json.loads((d / "reference.json").read_text()) if (d / "reference.json").exists() else [True] * len(ids)
    return ids, X, meta, ref


def _witnesses_of(image_id: str) -> set:
    rows = _con().execute("SELECT witness_id FROM image_witness WHERE image_id=?", (image_id,)).fetchall()
    return {r[0] for r in rows} or {image_id.split("/")[0]}


def similar_images(image_id: str, model_key: str = "default", k: int = 20, exclude_same_witness: bool = True) -> dict:
    """Images les plus proches dans un index pré-calculé. Exclut l'image elle-même, et par défaut
    toute image partageant un témoin avec elle (photographies de feuillets portant plusieurs
    actes comprises) ; seules les images autorisées comme références sont renvoyées."""
    idx = _load_index(model_key)
    if idx is None:
        return {"status": "indisponible", "reason": f"index visuel {model_key!r} absent ({INDEX_DIR})"}
    import numpy as np
    ids, X, meta, ref = idx
    if image_id not in ids:
        return {"status": "absent", "reason": f"{image_id} n'est pas dans l'index"}
    q = X[ids.index(image_id)]
    s = X @ q
    excl = _witnesses_of(image_id) if exclude_same_witness else set()
    order = np.argsort(-s)
    out = []
    for j in order:
        if ids[j] == image_id or not ref[j]:
            continue
        if excl and _witnesses_of(ids[j]) & excl:
            continue
        out.append({"image_id": ids[j], "similarity": round(float(s[j]), 4)})
        if len(out) >= k:
            break
    return {"query": image_id, "model": meta.get("model", model_key), "results": out,
            "epistemic_status": "résultat_experimental (similarité de représentation, pas une identification)"}


# --------------------------------------------------------------------------- réponse vérifiée
def answer_question(question: str) -> dict:
    """Question en langue naturelle → réponse tirée de la mémoire exacte et vérifiée (V1–V6), ou
    abstention motivée. Aucune affirmation ne vient des poids d'un modèle (karolin.inference.grounded)."""
    from karolin.inference.grounded import answer
    return answer(question)


def ask_model(question: str, model_dir: str | None = None) -> dict:
    """Réponse du modèle de langue L2 lisant la notice de la mémoire exacte, sous barrière déterministe
    (karolin.inference.reader) ; renvoie aussi la réponse des règles. Sans modèle installé : `modele_absent`."""
    from karolin.inference.reader import read
    return read(question, model_dir)


def ask_model_literature(question: str, query: str = "", model_dir: str | None = None) -> dict:
    """Le modèle L2 lit les passages de la littérature retrouvés pour `query` (ou la question) ; seule sort une
    citation retrouvée mot pour mot dans le passage désigné, avec référence et page imprimée."""
    from karolin.inference.reader import read_literature
    return read_literature(question, query, model_dir)


# --------------------------------------------------------------------------- connaissance de la littérature (étude)
def novelty_check(claim: str, k: int = 10) -> dict:
    """Une hypothèse a-t-elle déjà été formulée dans la littérature lue ? Passages les plus proches
    (publication, page imprimée, éléments réunis) et verdict relatif au corpus lu."""
    from karolin.knowledge.novelty import prior_statements
    return prior_statements(claim, k=k, db=DB)


def _lit_rows(sql: str, args: list) -> list[dict]:
    c = _con()
    c.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in c.execute(sql, args).fetchall()]
    except sqlite3.OperationalError as e:
        return [{"erreur": f"{e} : lancer python -m karolin.knowledge.scan"}]


def open_questions(topic: str = "", sovereign: str = "", category: str = "", query: str = "", limit: int = 50,
                   probables_seulement: bool = True) -> dict:
    """Passages où un auteur déclare une question non résolue, un débat, une anomalie ou une étude à faire.
    Par défaut, seulement les passages que le filtre appris juge probables (précision 0,74 [0,54–0,88], rappel 0,77
    sur 40 extraits de test ; relevé brut 0,55) ; probables_seulement=False rend tout le relevé."""
    sql = ("SELECT q.publication_id, q.page, q.label, q.cue, q.categories, q.topics, q.sovereigns, q.snippet, "
           "q.score_pertinence, "
           "p.title, p.authors, p.year FROM lit_open_question q LEFT JOIN publication p ON p.id = q.publication_id "
           "WHERE q.doublon_de IS NULL")
    if probables_seulement:
        sql += " AND (q.score_pertinence IS NULL OR q.score_pertinence >= 0.6)"
    args: list = []
    for col, val in (("q.topics", topic), ("q.sovereigns", sovereign), ("q.categories", category)):
        if val:
            sql += f" AND {col} LIKE ?"
            args.append(f'%"{val}"%')
    if query:
        sql += " AND q.snippet LIKE ?"
        args.append(f"%{query}%")
    sql += " ORDER BY q.score_pertinence DESC, (q.tier = 'coeur') DESC, length(q.sovereigns) DESC LIMIT ?"
    args.append(int(limit))
    rows = _lit_rows(sql, args)
    return {"n": len(rows), "passages": rows,
            "qualification": ("relevé par indices lexicaux puis filtre appris (evaluation/knowledge/open_questions_filter.json) : "
                              "précision 0,74 [0,54–0,88], rappel 0,77 ; à lire avant usage")}


def seal_legends(sovereign: str = "", query: str = "", limit: int = 100) -> dict:
    """Légendes sigillaires : catalogue Douët d'Arcq (mémoire exacte) + lectures relevées dans la littérature
    (publication, page, nom latin lu, souverains nommés autour)."""
    cat = _rows("SELECT id, sovereign_id, person, type, years, form_dim, legend, description, page FROM seal_type "
                "WHERE (? = '' OR sovereign_id = ?) AND (? = '' OR legend LIKE ? OR description LIKE ?)",
                [sovereign, sovereign, query, f"%{query}%", f"%{query}%"])
    sql = ("SELECT m.legend, m.normalized, m.latin_names, m.context_sovereigns, m.publication_id, m.page, m.label, "
           "p.title, p.authors, p.year FROM lit_legend_mention m LEFT JOIN publication p ON p.id = m.publication_id "
           "WHERE m.doublon_de IS NULL")
    args: list = []
    if sovereign:
        sql += " AND m.context_sovereigns LIKE ?"
        args.append(f'%"{sovereign}"%')
    if query:
        sql += " AND (m.legend LIKE ? OR m.normalized LIKE ?)"
        args += [f"%{query}%", f"%{query.upper()}%"]
    sql += " LIMIT ?"
    args.append(int(limit))
    return {"catalogue_douet_darcq": cat, "lectures_litterature": _lit_rows(sql, args),
            "qualification": "lectures relevées automatiquement (OCR) ; rattachement au souverain = candidats nommés autour"}


def monogram_passages(sovereign: str = "", query: str = "", limit: int = 100) -> dict:
    """Passages de la littérature sur les monogrammes (+ mentions des notices Karolin)."""
    sql = ("SELECT m.publication_id, m.page, m.label, m.sovereigns, m.latin_names, m.snippet, p.title, p.authors, p.year "
           "FROM lit_monogram_mention m LEFT JOIN publication p ON p.id = m.publication_id WHERE m.doublon_de IS NULL")
    args: list = []
    if sovereign:
        sql += " AND m.sovereigns LIKE ?"
        args.append(f'%"{sovereign}"%')
    if query:
        sql += " AND m.snippet LIKE ?"
        args.append(f"%{query}%")
    sql += " LIMIT ?"
    args.append(int(limit))
    wit = _rows("SELECT id, sovereign_id, year, monogram, act_type FROM witness WHERE monogram IS NOT NULL "
                "AND (? = '' OR sovereign_id = ?)", [sovereign, sovereign])
    return {"litterature": _lit_rows(sql, args), "notices_karolin": wit}


def pattern_candidates(kind: str = "", verdict: str = "", group: str = "", limit: int = 50) -> dict:
    """Régularités et anomalies mesurées dans la mémoire exacte (karolin.knowledge.patterns), avec test,
    exceptions nommées et verdict de nouveauté contre la littérature lue."""
    rows = _lit_rows("SELECT json FROM pattern_candidate WHERE (? = '' OR kind = ?) AND (? = '' OR grp = ?) ORDER BY id",
                     [kind, kind, group, group])
    out = []
    for r in rows:
        if "erreur" in r:
            return {"erreur": r["erreur"].replace("scan", "patterns")}
        c = json.loads(r["json"])
        if verdict and (c.get("nouveaute") or {}).get("verdict") != verdict:
            continue
        out.append(c)
        if len(out) >= limit:
            break
    return {"n": len(out), "candidats": out,
            "qualification": "candidats mesurés, pas des conclusions : relire les actes nommés, chercher les explications ordinaires"}


def first_attestations(concept: str, sovereign: str = "") -> dict:
    """Affirmations de « première attestation » relevées dans la littérature pour une notion (contre-sceau, intaille,
    cristal, plomb, or, buste, couronne, sceptre, trone, lauree, lys, globe, monogramme, lacs) et attestations datées
    de la même notion dans la mémoire exacte, côte à côte, pour vérifier une antériorité par la lecture."""
    from karolin.knowledge import anteriority as A
    claims = []
    if A.PRIVATE.exists():
        for line in A.PRIVATE.open(encoding="utf-8"):
            c = json.loads(line)
            if concept in c["concepts"] and (not sovereign or sovereign in c["sovereigns"]):
                claims.append(c)
    con = _con()
    att = A.memory_attestations(con).get(concept, [])
    if sovereign:
        att = [x for x in att if (x.get("sovereign") or x.get("issuer")) == sovereign]
    return {"notion": concept, "affirmations_litterature": claims, "attestations_memoire": att[:200],
            "evaluation": "rapprochement lexical mesuré : 0 antériorité retenue sur 13 candidats lus ; lire avant de conclure"}


def sovereign_atlas(sovereign: str) -> dict:
    """Atlas d'un souverain ou d'une reine : sceaux (catalogue, témoins, photographies, légendes lues,
    passages descriptifs et traits observés, questions ouvertes) et monogrammes, avec les LACUNES."""
    from karolin.knowledge import atlas
    con = _con()
    con.row_factory = sqlite3.Row
    try:
        return atlas.build_one(con, sovereign)
    except sqlite3.OperationalError as e:
        return {"erreur": f"{e} : lancer python -m karolin.knowledge.scan"}


def seal_dossier(sovereign: str) -> dict:
    """Dossier d'étude approfondie des sceaux d'un souverain : témoins avec état du sceau, vues et localisation
    du sceau dans l'image entière (coordonnées du maître), types Douët d'Arcq avec corrections argumentées,
    légendes lues, pages de la littérature filtrées des homonymes, voisins chronologiques et lacunes."""
    from karolin.knowledge import seal_dossier as sd
    try:
        return sd.build(sovereign)
    except Exception as e:  # base absente ou incomplète : le dire, ne rien inventer
        return {"erreur": f"{type(e).__name__}: {e}"}


def site_knowledge(query: str = "", kind: str = "", sovereign: str = "", entry_id: str = "", limit: int = 30) -> dict:
    """Textes du site Karolin absents des notices d'actes : trésors et objets royaux (bagues et matrices
    sigillaires comprises), effigies, les 52 souscriptions de K 2 n° 3 avec biographie des souscripteurs,
    articles de synthèse (monogramme royal, chancellerie et cour, derniers Carolingiens…), maires du palais,
    éditions et corpus de référence. entry_id renvoie une fiche entière (texte et JSON d'origine)."""
    if not _has_table("site_entry"):
        return {"erreur": "table site_entry absente : lancer python -m karolin.kb.site_extras"}
    if entry_id:
        r = _rows("SELECT * FROM site_entry WHERE id=?", (entry_id,))
        if not r:
            return {"erreur": f"fiche inconnue : {entry_id}"}
        d = dict(r[0]); d["raw"] = json.loads(d.pop("raw_json"))
        return d
    where, args = [], []
    if kind:
        where.append("e.kind=?"); args.append(kind)
    if sovereign:
        where.append("e.sovereign_id=?"); args.append(sovereign)
    if query:
        sql = ("SELECT e.id, e.kind, e.sovereign_id, e.act_id, e.title, snippet(fts_site, 3, '[', ']', '…', 40) AS extrait "
               "FROM fts_site f JOIN site_entry e ON e.id=f.id WHERE fts_site MATCH ?"
               + "".join(" AND " + w for w in where) + " ORDER BY rank LIMIT ?")
        rows = _rows(sql, (_fts_query(query), *args, limit))
    else:
        sql = ("SELECT e.id, e.kind, e.sovereign_id, e.act_id, e.title, substr(e.text, 1, 300) AS extrait FROM site_entry e"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY e.kind, e.id LIMIT ?")
        rows = _rows(sql, (*args, limit))
    kinds = dict(_con().execute("SELECT kind, count(*) FROM site_entry GROUP BY 1").fetchall())
    return {"resultats": [dict(r) for r in rows], "genres_disponibles": kinds}


def act_texts(query: str = "", sovereign: str = "", lang: str = "", limit: int = 30) -> dict:
    """Recherche dans les textes latins établis et les traductions françaises de 321 actes (archive complète du
    site). lang = latin | french | remarks restreint la colonne. Pour un acte précis : get_witness."""
    if not _has_table("act_text"):
        return {"erreur": "table act_text absente : lancer python -m karolin.kb.act_texts fetch puis ingest"}
    col = {"latin": 1, "french": 2, "remarks": 3}.get(lang, -1)
    q = _fts_query(query) if query else None
    if q and lang in ("latin", "french", "remarks"):
        q = f"{lang} : ({q})"
    sql = ("SELECT t.witness_id, w.sovereign_id, w.year, t.state, t.edition, "
           + (f"snippet(fts_act_text, {col}, '[', ']', '…', 30) AS extrait " if q else "substr(t.latin, 1, 200) AS extrait ")
           + ("FROM fts_act_text f JOIN act_text t ON t.witness_id=f.witness_id " if q else "FROM act_text t ")
           + "LEFT JOIN witness w ON w.id=t.witness_id WHERE 1=1"
           + (" AND fts_act_text MATCH ?" if q else "") + (" AND w.sovereign_id=?" if sovereign else "")
           + (" ORDER BY rank" if q else " ORDER BY w.year") + " LIMIT ?")
    args = [x for x in (q, sovereign or None) if x] + [limit]
    n = _con().execute("SELECT count(*) FROM act_text").fetchone()[0]
    return {"resultats": _rows(sql, tuple(args)), "actes_avec_texte": n}


def test_hypothesis(si: str, alors: str = "", population: str = "actes", emetteur: str = "", annee_min: int | None = None,
                    annee_max: int | None = None, comparer_emetteur: str = "", coupure_annee: int | None = None,
                    enonce: str = "", edition: str = "", annees_sures: bool = True, max_exceptions: int = 30) -> dict:
    """Met une hypothèse à l'épreuve sur la mémoire exacte : fréquences, table 2×2 et test exact de Fisher,
    exceptions NOMMÉES (acte, édition, page, extrait), répartition par émetteur et quart de siècle, comparaisons,
    contrôle de nouveauté de l'énoncé et limites applicables. Ne formule rien : compte et nomme."""
    from karolin.knowledge.hypotheses import test_hypothesis as th
    return th(si, alors, population, emetteur, annee_min, annee_max, comparer_emetteur, coupure_annee, enonce,
              max_exceptions, edition, annees_sures)


def list_traits(population: str = "actes") -> dict:
    """Traits disponibles pour test_hypothesis (avec leur fréquence) et syntaxe des traits composés."""
    from karolin.knowledge.hypotheses import known_traits
    return known_traits(population)


def read_handwriting(image_path: str, line: bool = False) -> dict:
    """Lecture HTR qualifiée (Kraken + CATMuS Medieval) d'une image de ligne ou de page : texte
    graphématique non édité, confiance par ligne, erreur mesurée sur le test CATMuS. Répond
    `available: false` (avec la raison) si Kraken n'est pas installé : jamais de lecture simulée."""
    from karolin.htr.read import read_image
    return read_image(image_path, line)
