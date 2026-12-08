"""Examen « par cœur » : questions fermées sur TOUT ce que la mémoire exacte contient, réponse mot pour mot.

Ce module étend les sondes des témoins (`karolin.training.probes`) à tout ce que le modèle doit savoir sans
consulter la mémoire :
- types de sceaux Douët d'Arcq : légende, description, forme, attribution (corrections comprises) ;
- souverains : règne, naissance, mort, sépulture ;
- souscriptions du diplôme de Clovis II (K 2 n° 3) : lecture latine, traduction, qualité du souscripteur ;
- textes des actes : incipit latin, édition suivie, état du texte ;
- trésors et effigies : conservation, inventaire, matière, date.

Chaque question porte sur un champ non vide. La réponse attendue est la valeur du champ, sa source est citée.
Un champ vide ne donne aucune question : l'abstention est déjà mesurée par `probes`.

Partition : 10 % des entités (empreinte stable) sont tenues hors de la supervision. Pour elles, on mesure si un
fait lu dans une fiche est restitué sous une forme de question jamais vue. Toutes les fiches restent dans le corpus,
car l'objectif est de tout savoir par cœur.

Notation (`score`) : la réponse est juste si la valeur attendue, normalisée (casse, espaces, ponctuation), y figure
en entier. Pour une valeur longue (plus de 12 mots), il faut au moins 80 % des mots attendus dans l'ordre.

Sortie : data/training/exam_par_coeur/{train,eval}.jsonl et MANIFEST.json (non versionnés) ; comptes sur stdout.
Usage : python -m karolin.training.exam_par_coeur
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def bucket(key: str, pct: int) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100 < pct


def _has(con, t):
    return con.execute("SELECT 1 FROM sqlite_master WHERE name=?", (t,)).fetchone() is not None


def questions(con: sqlite3.Connection):
    """(entité, domaine, champ, question, réponse, source) pour chaque champ non vide."""
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    for s in con.execute("SELECT * FROM seal_type ORDER BY num"):
        e, src, n = f"seal_type:{s['id']}", s["provenance"], s["num"]
        for f, q in (("legend", f"Quelle est la légende du sceau n° {n} de Douët d'Arcq (Collection de sceaux, 1863) ?"),
                     ("description", f"Comment Douët d'Arcq décrit-il le sceau n° {n} ?"),
                     ("form_dim", f"Quelles sont la forme et les dimensions du sceau n° {n} de Douët d'Arcq ?"),
                     ("person", f"Quel titre Douët d'Arcq donne-t-il au titulaire du sceau n° {n} ?"),
                     ("years", f"À quelle année Douët d'Arcq rapporte-t-il le sceau n° {n} ?")):
            if s[f]:
                yield e, "sceau", f, q, str(s[f]).strip(), src
        if s["sovereign_id"]:
            yield (e, "sceau", "attribution", f"À quel souverain la mémoire Karolin attribue-t-elle le sceau n° {n} de Douët d'Arcq ?",
                   sov.get(s["sovereign_id"], s["sovereign_id"]), src)
    for s in con.execute("SELECT * FROM sovereign ORDER BY id"):
        e, src, nm = f"sovereign:{s['id']}", s["provenance"], s["name"]
        for f, q in (("reign", f"Quelles sont les dates de règne de {nm} ?"), ("birth", f"Quand {nm} est-il né ?"),
                     ("death", f"Quand {nm} est-il mort ?"), ("burial", f"Où {nm} a-t-il été inhumé ?"),
                     ("dynasty", f"À quelle dynastie appartient {nm} ?")):
            if s[f]:
                yield e, "souverain", f, q, str(s[f]).strip(), src
    if _has(con, "site_entry"):
        for x in con.execute("SELECT * FROM site_entry WHERE kind='souscription' ORDER BY id"):
            r = json.loads(x["raw_json"])["souscription"]
            e, src, who = f"site:{x['id']}", x["provenance"], r.get("n")
            if r.get("la"):
                yield e, "souscription", "lecture", f"Que lit-on dans la souscription de {who} au diplôme de Clovis II de 654 (K 2, n° 3) ?", r["la"], src
            if r.get("tr"):
                yield e, "souscription", "traduction", f"Comment traduire la souscription de {who} au diplôme de Clovis II de 654 ?", r["tr"], src
            if r.get("r"):
                yield e, "souscription", "qualite", f"Quelle est la qualité de {who}, souscripteur du diplôme de Clovis II de 654 ?", r["r"], src
        for x in con.execute("SELECT * FROM site_entry WHERE kind IN ('tresor','portrait') ORDER BY id"):
            r = json.loads(x["raw_json"])
            e, src, t = f"site:{x['id']}", x["provenance"], r.get("titre")
            for f, q in (("conservation", f"Où est conservé l'objet « {t} » ?"), ("inventaire", f"Quel est le numéro d'inventaire de « {t} » ?"),
                         ("matiere", f"En quelle matière est « {t} » ?"), ("date", f"De quand date « {t} » ?")):
                if isinstance(r.get(f), str) and r[f].strip():
                    yield e, "trésor", f, q, r[f].strip(), src
    if _has(con, "act_text"):
        for t in con.execute("SELECT * FROM act_text ORDER BY witness_id"):
            e, src, w = f"act_text:{t['witness_id']}", t["provenance"], t["witness_id"]
            if t["latin"]:
                inc = " ".join(t["latin"].split()[:12])
                yield e, "texte d'acte", "incipit", f"Par quels mots commence le texte latin de l'acte {w} ?", inc, src
            if t["edition"]:
                yield e, "texte d'acte", "edition", f"Quelle édition donne le texte de l'acte {w} ?", t["edition"], src
            if t["state"]:
                yield e, "texte d'acte", "etat", f"Le texte de l'acte {w} est-il conservé en entier ou en partie ?", t["state"], src


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9ɔ]+", s)


def score(expected: str, answer: str) -> bool:
    e, a = norm(expected), norm(answer)
    if not e:
        return False
    if len(e) <= 12:
        return " ".join(e) in " ".join(a)
    i = hit = 0                      # sous-suite ordonnée : au moins 80 % des mots attendus, dans l'ordre
    for w in a:
        if i < len(e) and w == e[i]:
            hit += 1; i += 1
        elif w in e[i:i + 3]:
            j = e.index(w, i); hit += 1; i = j + 1
    return hit >= 0.8 * len(e)


def build(db: Path, out: Path) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    out.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    with (out / "train.jsonl").open("w", encoding="utf-8") as ft, (out / "eval.jsonl").open("w", encoding="utf-8") as fe:
        for ent, dom, field, q, a, src in questions(con):
            held = bucket(ent, 10)
            rec = {"id": f"exam:{ent}:{field}", "entity": ent, "domain": dom, "field": field, "question": q,
                   "answer": a, "source": src, "match": "contenu normalisé"}
            (fe if held else ft).write(json.dumps(rec, ensure_ascii=False) + "\n")
            cnt[("eval" if held else "train", dom)] += 1
            if not held and bucket(rec["id"], 5):
                fe.write(json.dumps(rec | {"seen": True}, ensure_ascii=False) + "\n")
                cnt[("eval_seen", dom)] += 1
    stats = {f"{a}/{b}": n for (a, b), n in sorted(cnt.items())}
    manifest = {"db_sha256": hashlib.sha256(db.read_bytes()).hexdigest(), "counts": stats,
                "files": {s: hashlib.sha256((out / f"{s}.jsonl").read_bytes()).hexdigest() for s in ("train", "eval")}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "training" / "exam_par_coeur"))
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.db), Path(a.out)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
