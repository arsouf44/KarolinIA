"""Corpus texte d'entraînement v0 (tâche D10), assemblé depuis la mémoire exacte (knowledge/karolin.db).

Aucun texte n'entre dans le corpus sans statut E (entraînement) établi à « oui » (registre des droits,
cahier §9-10). Chaque segment garde sa provenance (publication, pages, source d'acquisition) : le
modèle apprend des passages situés, et l'évaluation peut retrouver le passage exact.

Composantes :
  - littérature : pages intégrales des publications « texte extrait » dont le droit E est établi ;
    segments de ≤ SEG_WORDS mots coupés aux limites de page, en-tête bibliographique répété,
    repères de page `[p. <pagination imprimée>]` ou `[f. <rang du feuillet>]` ;
  - fiches : témoins et actes du site Karolin (données du commanditaire), types de sceaux de
    Douët d'Arcq (1863, domaine public), souverains. Un champ vide n'est jamais rempli : la fiche
    dit seulement ce que la notice contient.
Dédoublonnage exact des pages (texte normalisé) : un article retrouvé à la fois dans un volume
d'Internet Archive et comme article n'est compté qu'une fois (l'article, mieux attribué, passe
d'abord). Pages illisibles (OCR défaillant : part de caractères usuels < 0,6) écartées.
Partition par publication (empreinte de l'identifiant) : 2 % test, 2 % validation, le reste
entraînement ; les fiches sont toutes en entraînement (objectif de mémorisation exacte, mesuré par
des sondes sur ces mêmes fiches). Les recadrages et pages d'un même document ne sont jamais répartis
entre plusieurs partitions.

Sorties (non versionnées, data/training/ est exclu du dépôt public) :
  data/training/text_v0/{train,val,test}.jsonl et MANIFEST.json (comptes, empreintes, exclusions).
Le manifeste est copié dans research/training/<nom du corpus>_manifest.json (versionné, sans texte).

Usage : python -m karolin.training.text_corpus [--tokenizer Qwen/Qwen3-8B] [--db knowledge/karolin.db]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEG_WORDS = 1400
CARD_RIGHTS = {
    "witness": "oui (données du site Karolin publiées par le commanditaire)",
    "seal_type": "oui (Douët d'Arcq 1863, domaine public)",
    "sovereign": "oui (données du site Karolin publiées par le commanditaire)",
    "act_text": "oui (textes et traductions du site Karolin, archive du commanditaire ; éditions librement accessibles)",
    "site_entry": "oui (rubriques du site Karolin publiées par le commanditaire)",
}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def legible(t: str) -> float:
    s = re.sub(r"\s+", "", t)
    if not s:
        return 0.0
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿŒœ0-9.,;:'’«»()\-]", s)) / len(s)


RELEVANCE_PRIORITY = {"coeur": 1, "pertinent": 2, "peripherique": 3, "hors_sujet": 4}


def priority(rec: dict) -> int:
    """Ordre de consommation quand le budget de calcul ne permet pas tout le corpus (cahier §21.1).

    Avec les paliers de pertinence (corpus v1, karolin.training.relevance) : 0 fiches (mémoire exacte) ;
    1 pages `coeur` ; 2 `pertinent` ; 3 `peripherique` ; 4 `hors_sujet` (poids nul). Une édition de
    diplômes contenue dans un volume d'Internet Archive passe ainsi avant un article périphérique.
    Sans paliers (corpus v0, gelé) : 0 fiches ; 1 bibliographie Karolin, dépôts et liste du
    commanditaire ; 2 publications découvertes (OpenAlex) ; 3 volumes entiers d'Internet Archive."""
    if rec["kind"] != "littérature":
        return 0
    if rec.get("relevance"):
        return RELEVANCE_PRIORITY[rec["relevance"]]
    pid = rec["ref"]["publication_id"]
    if pid.startswith("pub:iavol:"):
        return 3
    if pid.startswith("pub:oa:"):
        return 2
    return 1


def split_of(key: str) -> str:
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100
    return "test" if h < 2 else ("val" if h < 4 else "train")


def rights_E(rights_json: str | None) -> str | None:
    try:
        r = json.loads(rights_json or "{}")
    except json.JSONDecodeError:
        return None
    e = str(r.get("E") or "")
    return e if e.lower().startswith("oui") else None


def header(pub: sqlite3.Row) -> str:
    bits = [pub["authors"], pub["title"], pub["venue"], pub["year"]]
    return " — ".join(str(b).strip() for b in bits if b and str(b).strip())


def load_relevance(path: Path) -> dict:
    """(publication, page) → palier, depuis data/training/relevance_pages.jsonl."""
    rel = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rel[(r["publication_id"], r["page"])] = r["tier"]
    return rel


PROMOTE_TABLES = ("lit_seal_passage", "lit_legend_mention", "lit_monogram_mention")


def promote_sigillary_pages(db: Path, relevance: dict) -> int:
    """Toute page où le balayage a trouvé un passage sigillaire, une légende lue ou une mention de monogramme
    passe au moins au palier `pertinent` (poids 1) : rien sur les sceaux, légendes et monogrammes n'est sous-pondéré
    (exigence du commanditaire, 2026-12-08). Renvoie le nombre de pages promues."""
    con = sqlite3.connect(db)
    n = 0
    for t in PROMOTE_TABLES:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone():
            continue
        for pid, page in con.execute(f"SELECT DISTINCT publication_id, page FROM {t} WHERE doublon_de IS NULL"):
            if relevance.get((pid, page)) in ("peripherique", "hors_sujet", None):
                relevance[(pid, page)] = "pertinent"
                n += 1
    return n


def sponsor_deposits() -> set[str]:
    """Publications déposées par le commanditaire (research/bibliography/coverage_depot.jsonl)."""
    p = ROOT / "research" / "bibliography" / "coverage_depot.jsonl"
    if not p.exists():
        return set()
    out = set()
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        if (r.get("provenance") or {}).get("deposited_by") == "commanditaire" and r.get("pub_id"):
            out.add(r["pub_id"])
    return out


def literature_segments(con: sqlite3.Connection, excl: collections.Counter, seen: set[str], dup_group: dict | None = None,
                        relevance: dict | None = None, force_train: set[str] | None = None):
    """Segments de littérature. Avec ``relevance``, un segment ne mêle jamais deux paliers : il est coupé
    au changement de palier et porte ``relevance`` et ``weight`` (poids d'échantillonnage).
    ``force_train`` : publications déposées par le commanditaire pour l'entraînement ; elles vont en
    entraînement avec tout leur groupe de quasi-doublons (aucune fuite vers validation ou test)."""
    from karolin.training.relevance import TIER_WEIGHT
    dup_group = dup_group or {}
    forced_keys = {dup_group.get(p, p) for p in (force_train or ())}
    pubs = con.execute("""SELECT p.* FROM publication p
                          WHERE EXISTS (SELECT 1 FROM literature_page l WHERE l.publication_id = p.id)""").fetchall()
    # articles avant volumes entiers : la page dédoublonnée reste attribuée à l'article
    pubs.sort(key=lambda p: (p["id"].startswith("pub:iavol:"), p["id"]))
    for pub in pubs:
        E = rights_E(pub["rights"])
        if not E:
            excl["littérature : droit E non établi (publications)"] += 1
            continue
        rows = con.execute("SELECT page, label, text, source FROM literature_page WHERE publication_id=? ORDER BY page",
                           (pub["id"],)).fetchall()
        head = header(pub)
        buf, words, first, cur_tier = [], 0, None, None
        def flush():
            nonlocal buf, words, first
            if buf:
                last = buf[-1][0]
                text = f"{head}\n" + "\n".join(t for _, t in buf)
                rec = {"id": f"lit:{pub['id']}:{first}-{last}", "kind": "littérature", "split": "train" if dup_group.get(pub["id"], pub["id"]) in forced_keys else split_of(dup_group.get(pub["id"], pub["id"])),
                       "ref": {"publication_id": pub["id"], "pages": [first, last], "source": rows[0]["source"]},
                       "rights_E": E, "text": text}
                if relevance is not None:
                    rec["relevance"] = cur_tier
                    rec["weight"] = TIER_WEIGHT[cur_tier]
                yield rec
            buf, words, first = [], 0, None
        for r in rows:
            t = (r["text"] or "").strip()
            if len(t) < 40:
                excl["pages vides ou quasi vides"] += 1
                continue
            if legible(t) < 0.6:
                excl["pages illisibles (lisibilité < 0,6)"] += 1
                continue
            h = hashlib.sha1(norm(t).encode()).hexdigest()
            if h in seen:
                excl["pages en double (texte identique)"] += 1
                continue
            seen.add(h)
            mark = f"[p. {r['label']}]" if r["label"] else f"[f. {r['page']}]"
            w = len(t.split())
            tier = None
            if relevance is not None:
                tier = relevance.get((pub["id"], r["page"]))
                if tier is None:
                    excl["pages sans palier de pertinence (KB plus récente que le calcul)"] += 1
                    tier = "peripherique"
            if words and (words + w > SEG_WORDS or tier != cur_tier):
                yield from flush()
            cur_tier = tier
            if first is None:
                first = r["page"]
            buf.append((r["page"], f"{mark}\n{t}"))
            words += w
        yield from flush()


def _line(label: str, v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return f"{label} : {s}" if s else None


def witness_cards(con: sqlite3.Connection):
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    for w in con.execute("SELECT * FROM witness ORDER BY id"):
        a = con.execute("SELECT * FROM legal_act WHERE id=?", (w["legal_act_id"],)).fetchone()
        imgs = con.execute("SELECT view, count(*) FROM image_witness WHERE witness_id=? GROUP BY view", (w["id"],)).fetchall()
        lines = [f"Notice Karolin du témoin {w['id']}",
                 _line("Titre", w["title"]),
                 _line("Souverain", sov.get(w["sovereign_id"], w["sovereign_id"])),
                 _line("Date (telle que donnée par la notice)", w["date_text"]),
                 _line("Année normalisée", w["year"]),
                 _line("Lieu", w["place"]),
                 _line("Type d'acte", w["act_type_label"]),
                 _line("Bénéficiaire", w["beneficiary"]),
                 _line("Analyse", w["analysis"] or (a["analysis"] if a else None)),
                 _line("Tradition", w["tradition"]),
                 _line("Cote", w["shelfmark"]),
                 _line("Cote (musée)", w["shelfmark_museum"]),
                 _line("Dépôt", w["depository_full"] or w["depository"]),
                 _line("Support", w["support"]),
                 _line("Matière", w["material"]),
                 _line("Dimensions", w["dimensions"]),
                 _line("Sceau", w["seal_status"]),
                 _line("Monogramme", w["monogram"]),
                 _line("Notes", w["notes"]),
                 _line("Commentaire", w["commentary"]),
                 _line("Bibliographie", w["bibliography"]),
                 _line("Photographies (vues)", ", ".join(f"{v or '?'} ×{n}" for v, n in imgs) if imgs else None),
                 _line("Source", w["provenance"])]
        yield {"id": f"card:witness:{w['id']}", "kind": "fiche témoin", "split": "train",
               "ref": {"witness_id": w["id"], "legal_act_id": w["legal_act_id"], "provenance": w["provenance"]},
               "rights_E": CARD_RIGHTS["witness"], "text": "\n".join(l for l in lines if l)}


def seal_cards(con: sqlite3.Connection):
    for s in con.execute("SELECT * FROM seal_type ORDER BY num"):
        attrib = None
        if s["sovereign_id"]:
            nm = con.execute("SELECT name FROM sovereign WHERE id=?", (s["sovereign_id"],)).fetchone()
            attrib = (nm[0] if nm else s["sovereign_id"]) + (
                " (attribution corrigée, voir data/corrections/seal_types.json : " + s["provenance"].split("correction:", 1)[1]
                if "correction:" in (s["provenance"] or "") else "")
        lines = [f"Douët d'Arcq, Collection de sceaux (1863), n° {s['num']}",
                 _line("Personne", s["person"]), _line("Attribution dans la mémoire Karolin", attrib), _line("Type", s["type"]), _line("Années", s["years"]),
                 _line("Forme et dimensions", s["form_dim"]), _line("Description", s["description"]),
                 _line("Légende", s["legend"]), _line("Page de l'inventaire", s["page"]),
                 _line("Conservation", s["conservation"]), _line("Note", s["note"]), _line("Source", s["provenance"])]
        yield {"id": f"card:seal_type:{s['id']}", "kind": "fiche type de sceau", "split": "train",
               "ref": {"seal_type_id": s["id"], "provenance": s["provenance"]},
               "rights_E": CARD_RIGHTS["seal_type"], "text": "\n".join(l for l in lines if l)}


def sovereign_cards(con: sqlite3.Connection):
    for s in con.execute("SELECT * FROM sovereign ORDER BY id"):
        n = con.execute("SELECT count(*) FROM witness WHERE sovereign_id=?", (s["id"],)).fetchone()[0]
        lines = [f"Souverain : {s['name']}", _line("Dynastie", s["dynasty"]), _line("Règne", s["reign"]),
                 _line("Naissance", s["birth"]), _line("Mort", s["death"]), _line("Sépulture", s["burial"]),
                 _line("Qualité", s["kind"]), _line("Notice", s["bio"]),
                 f"Témoins dans le corpus Karolin : {n}", _line("Source", s["provenance"])]
        yield {"id": f"card:sovereign:{s['id']}", "kind": "fiche souverain", "split": "train",
               "ref": {"sovereign_id": s["id"], "provenance": s["provenance"]},
               "rights_E": CARD_RIGHTS["sovereign"], "text": "\n".join(l for l in lines if l)}


def _chunks(words: list[str], n: int = SEG_WORDS) -> list[str]:
    return [" ".join(words[i:i + n]) for i in range(0, len(words), n)] or [""]


def act_text_cards(con: sqlite3.Connection):
    """Texte latin établi et traduction de chaque acte (archive du site) : un segment par partie si l'acte est long."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='act_text'").fetchone():
        return
    for t in con.execute("SELECT t.*, w.title, w.date_text FROM act_text t LEFT JOIN witness w ON w.id=t.witness_id "
                         "ORDER BY t.witness_id"):
        head = [f"Texte de l'acte {t['witness_id']}" + (f" — {t['title']}" if t["title"] else ""),
                _line("Date", t["date_text"]), _line("Édition suivie", t["edition"]), _line("État du texte", t["state"]),
                _line("Remarques d'établissement", t["remarks"])]
        head = "\n".join(l for l in head if l)
        for lang, col in (("Texte latin", "latin"), ("Traduction française", "french")):
            if not t[col]:
                continue
            parts = _chunks(t[col].split())
            for i, part in enumerate(parts):
                suffix = f" (partie {i + 1}/{len(parts)})" if len(parts) > 1 else ""
                yield {"id": f"card:act_text:{t['witness_id']}:{col}:{i}", "kind": "texte d'acte", "split": "train",
                       "ref": {"witness_id": t["witness_id"], "lang": col, "provenance": t["provenance"]},
                       "rights_E": CARD_RIGHTS["act_text"], "text": f"{head}\n{lang}{suffix} :\n{part}"}


def site_cards(con: sqlite3.Connection):
    """Rubriques du site hors notices : trésors, effigies, souscriptions et biographies, articles, éditions."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='site_entry'").fetchone():
        return
    for e in con.execute("SELECT * FROM site_entry ORDER BY id"):
        parts = _chunks((e["text"] or "").split())
        for i, part in enumerate(parts):
            suffix = f" (partie {i + 1}/{len(parts)})" if len(parts) > 1 else ""
            yield {"id": f"card:site:{e['id']}:{i}", "kind": "fiche du site", "split": "train",
                   "ref": {"site_entry_id": e["id"], "provenance": e["provenance"]},
                   "rights_E": CARD_RIGHTS["site_entry"],
                   "text": f"Site Karolin, {e['kind'].replace('_', ' ')} : {e['title']}{suffix}\n{part}"}


def build(db: Path, out: Path, tokenizer: str | None, near_dups: Path | None = None,
          relevance_path: Path | None = None) -> dict:
    from karolin.training.near_dups import load_groups
    from karolin.training.relevance import TIER_WEIGHT
    dup_group = load_groups(near_dups) if near_dups else {}
    relevance = load_relevance(relevance_path) if relevance_path else None
    promoted = promote_sigillary_pages(db, relevance) if relevance is not None else 0
    forced = sponsor_deposits()
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    out.mkdir(parents=True, exist_ok=True)
    tok = None
    if tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer)
    excl: collections.Counter = collections.Counter()
    seen: set[str] = set()
    stats = collections.defaultdict(lambda: collections.Counter())
    files = {s: (out / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "val", "test")}
    pubs_by_split = collections.defaultdict(set)
    try:
        for gen in (literature_segments(con, excl, seen, dup_group, relevance, forced), witness_cards(con), seal_cards(con), sovereign_cards(con),
                    act_text_cards(con), site_cards(con)):
            for rec in gen:
                n_tok = len(tok(rec["text"], add_special_tokens=False)["input_ids"]) if tok else None
                rec["n_words"] = len(rec["text"].split())
                rec["priority"] = priority(rec)
                if n_tok is not None:
                    rec["n_tokens"] = n_tok
                files[rec["split"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
                k = (rec["split"], f'{rec["kind"]} (priorité {rec["priority"]})')
                stats[k]["segments"] += 1
                stats[k]["words"] += rec["n_words"]
                stats[k]["chars"] += len(rec["text"])
                if n_tok is not None:
                    stats[k]["tokens"] += n_tok
                stats[k]["weighted_words"] += round(rec.get("weight", 1.0) * rec["n_words"])
                if rec["kind"] == "littérature":
                    pubs_by_split[rec["split"]].add(rec["ref"]["publication_id"])
    finally:
        for f in files.values():
            f.close()
    leak = {f"{a}∩{b}": len(pubs_by_split[a] & pubs_by_split[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    manifest = {
        "dataset": "karolin-" + out.name.replace("_", "-"), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "near_duplicate_groups": len(set(dup_group.values())),
        "db": str(db), "db_sha256": hashlib.sha256(db.read_bytes()).hexdigest(),
        "tokenizer": tokenizer or "aucun (mots seulement)", "segment_max_words": SEG_WORDS,
        "files": {s: {"sha256": hashlib.sha256((out / f"{s}.jsonl").read_bytes()).hexdigest(),
                      "bytes": (out / f"{s}.jsonl").stat().st_size} for s in ("train", "val", "test")},
        "by_split_kind": {f"{s}/{k}": dict(c) for (s, k), c in sorted(stats.items())},
        "publications_with_text_by_split": {s: len(v) for s, v in pubs_by_split.items()},
        "publication_leakage_between_splits": leak,
        "exclusions": dict(excl),
        "relevance": ({"pages_file": str(relevance_path),
                       "pages_file_sha256": hashlib.sha256(relevance_path.read_bytes()).hexdigest(),
                       "weights": TIER_WEIGHT,
                       "priority": "0 fiches, 1 coeur, 2 pertinent, 3 peripherique, 4 hors_sujet (poids 0)"}
                      if relevance_path else None),
        "rule": "aucun texte sans droit E = oui ; fiches : champs vides jamais complétés ; dépôts du commanditaire toujours en entraînement",
        "sponsor_deposits_forced_train": sorted(forced),
        "sigillary_pages_promoted_to_pertinent": promoted,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    reg = ROOT / "research" / "training"
    reg.mkdir(parents=True, exist_ok=True)
    (reg / f"{out.name}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "text_v0"))
    ap.add_argument("--tokenizer", default=None, help="identifiant Hugging Face du tokeniseur de comptage")
    ap.add_argument("--near-dups", default=None, help="paires de quasi-doublons (karolin.training.near_dups) : un groupe = une partition")
    ap.add_argument("--relevance", default=None, help="paliers de pertinence par page (karolin.training.relevance) : corpus v1")
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.db), Path(a.out), a.tokenizer, Path(a.near_dups) if a.near_dups else None,
                           Path(a.relevance) if a.relevance else None), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
