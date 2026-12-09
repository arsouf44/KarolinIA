"""Mémoire exacte d'abord : réponses tirées directement de la base KAROLIN, avec leur source.

Exigence du commanditaire (2026-12-09) : « Le monogramme, légende, témoins, type de sceau, actes etc…
particulièrement les sceaux et tout DOIVENT ÊTRE PARFAITS ». Ces questions sont des RECHERCHES dans une
mémoire qui existe mot pour mot (inventaire de Douët d'Arcq, notices Karolin, lectures de légendes et mentions
de monogrammes relevées dans la littérature lue, recognitions des éditions) : un réseau ne doit pas les réciter,
le système les retrouve. Le modèle reste utile pour lire une preuve et rédiger ; la barrière (`fact_gate`)
décide ; quand la sortie du modèle est rejetée, c'est la réponse de la mémoire exacte qui sort, déclarée comme
telle (`par: memoire_exacte`).

Les réponses sont produites par LES MÊMES fonctions que le jeu v3 (`karolin.training.sft_v3`), appliquées à la
base actuelle et à TOUTES les entrées (aucun tirage) : même forme, même source. Limite déclarée : la justesse est
celle de la base. Une source non acquise (Dalas 1991, Nielen 2011) ou un passage non extrait n'y figure pas ;
la réponse est alors l'abstention motivée, jamais une valeur devinée.

Usage : `answer(item)` pour une question du jeu v3 (identifiants seulement, jamais `answer`) ;
        python -m karolin.inference.exact_memory --eval   → evaluation/results/system_v3.json
"""
from __future__ import annotations

import collections
import json
import random
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from karolin.training.sft_v3 import (DB, DONT_KNOW, SEAL_STATUS, chancery, literature_atlas, seal_ref, seal_types,
                                     sovereign_witness_summaries)

ROOT = Path(__file__).resolve().parents[3]
ABSTAIN_NOTICE = "La notice Karolin ne l'indique pas."
ABSTAIN_EVIDENCE = "La preuve fournie ne l'indique pas."
LIT_ABSENT = "Aucun des passages fournis ne contient ce texte."


def _con():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


@lru_cache(maxsize=1)
def _sov() -> dict:
    with _con() as con:
        return {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}


@lru_cache(maxsize=1)
def _index() -> dict:
    """Toutes les réponses de la mémoire exacte, rangées par identifiants (un passage sur la base)."""
    rnd = random.Random(0)                        # le tirage ne choisit que des formulations de question, pas les réponses
    idx = collections.defaultdict(dict)
    with _con() as con:
        rows = seal_types(con, rnd) + sovereign_witness_summaries(con, rnd) + literature_atlas(con, rnd) + chancery(con, rnd)
    for r in rows:
        f = r.get("fact") or {}
        k = r["kind"]
        if k == "sceau_type":
            idx[k][(f["id"], f["field"])] = r["answer"]
        elif k == "temoins_souverain" and f.get("field") == "best_seal_witness":
            idx[k][(f["id"], "meilleur")] = r["answer"]
        elif k == "temoins_souverain":
            idx[k][(f["sovereign_id"], f["aspect"])] = r["answer"]
        else:
            idx[k][f["sovereign_id"]] = r["answer"]
    return idx


def witness_field(wid: str, field: str) -> str:
    with _con() as con:
        w = con.execute("SELECT * FROM witness WHERE id=?", (wid,)).fetchone()
    if w is None:
        return DONT_KNOW.format(reason=f"le témoin {wid} n'est pas dans la mémoire Karolin")
    w = dict(w)
    raw = (_sov().get(w["sovereign_id"]) or "") if field == "sovereign" else (str(w.get(field) or "").strip())
    if not raw:
        return DONT_KNOW.format(reason=f"la notice Karolin du témoin {wid} ne l'indique pas")
    shown = SEAL_STATUS.get(raw, raw) if field == "seal_status" else raw
    return f"{shown} (notice Karolin {wid})"


def seal_field(type_id: str, field: str) -> str | None:
    a = _index()["sceau_type"].get((type_id, field))
    if a:
        return a
    with _con() as con:
        t = con.execute("SELECT * FROM seal_type WHERE id=?", (type_id,)).fetchone()
    if t is None:
        return None
    return DONT_KNOW.format(reason=f"Douët d'Arcq ne donne pas ce renseignement pour le n° {t['num']} ({seal_ref(dict(t))})")


def sovereign_seals(sid: str) -> str | None:
    return _index()["sceaux_souverain"].get(sid)


def sovereign_witnesses(sid: str, aspect: str) -> str | None:
    return _index()["temoins_souverain"].get((sid, aspect))


def legends(sid: str) -> str | None:
    return _index()["legende_litterature"].get(sid)


def monograms(sid: str) -> str | None:
    return _index()["monogramme_litterature"].get(sid)


def chancery_names(sid: str) -> str | None:
    return _index()["chancellerie"].get(sid)


def incarnation(act_id: str) -> str:
    from karolin.knowledge.patterns import year_and_source
    with _con() as con:
        r = con.execute("SELECT dating, header FROM edition_act WHERE id=?", (act_id,)).fetchone()
    if r is None:
        return ABSTAIN_EVIDENCE
    y, src = year_and_source(r[0], r[1])
    return str(y) if src == "incarnation" and y else ABSTAIN_EVIDENCE


def _evidence(prompt: str) -> str:
    return prompt.split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0] if "Preuve :\n" in prompt else ""


def notice_reading(item: dict) -> str | None:
    """Formes « preuve fournie » sur une notice : la lecture se fait sur la preuve MONTRÉE (jamais sur la base seule)."""
    from karolin.inference.reader import parse_evidence
    ev_wid, values = parse_evidence(_evidence(item["prompt"]))
    wid, field, k = item.get("witness_id"), item.get("field"), item["kind"]
    if ev_wid and wid and ev_wid != wid:
        return (f"La preuve fournie concerne le témoin {ev_wid}, pas le témoin {wid} : "
                "je ne peux pas répondre à partir d'elle.")
    if k == "premisse":
        sup = values.get("support")
        return (f"La prémisse est fausse : la notice Karolin {wid} indique le support « {sup} », pas le papyrus."
                if sup and "papyrus" not in sup.lower() else None)
    v = values.get(field) if field else None
    if not v:
        head = "Notice Karolin du témoin" in _evidence(item["prompt"])
        return ABSTAIN_NOTICE if head else ABSTAIN_EVIDENCE
    return f"{v} (notice Karolin {wid})"


def literature_source(item: dict) -> str | None:
    """« Retrouve la source exacte de ce texte » : le texte cité est cherché mot pour mot dans les passages montrés."""
    from karolin.training.audit import parse_passages
    ps = parse_passages(_evidence(item["prompt"]))
    target = item.get("target") or ""
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
    hits = [k for k in sorted(ps) if norm(target) and norm(target) in norm(ps[k].get("text", ""))]
    if not hits:
        return LIT_ABSENT
    p = ps[hits[0]]
    return f"[{hits[0]}] {p['ref']}, p. {p['page']}"


def implication(item: dict) -> str:
    from karolin.inference.fact_gate import check_implication
    g = check_implication("IMPLIQUE", item["statement"], item["prompt"], item.get("publications"))
    return "IMPLIQUE" if g["decision"] == "verifie" else "N'IMPLIQUE PAS"


def answer(item: dict) -> str | None:
    """Réponse de la mémoire exacte pour une question v3, à partir des seuls identifiants ; None si la forme
    relève du modèle seul (extrait choisi dans des passages, plan d'outils)."""
    k, f = item["kind"], item.get("fact") or {}
    if k == "temoin_par_coeur":
        return witness_field(f["id"], f["field"])
    if k == "sceau_type":
        return seal_field(f["id"], f["field"])
    if k == "sceaux_souverain":
        return sovereign_seals(f["sovereign_id"]) or DONT_KNOW.format(
            reason=f"l'inventaire de Douët d'Arcq tel qu'il est dans la mémoire Karolin ne décrit aucun type de sceau de "
                   f"{_sov().get(f['sovereign_id'], f['sovereign_id'])}")
    if k == "temoins_souverain":
        if f.get("field") == "best_seal_witness":
            return sovereign_witnesses(f["id"], "meilleur")
        name = _sov().get(f["sovereign_id"], f["sovereign_id"])
        return sovereign_witnesses(f["sovereign_id"], f["aspect"]) or DONT_KNOW.format(
            reason=f"aucune notice Karolin de {name} ne signale de "
                   f"{'sceau conservé' if f['aspect'] == 'sceau' else 'monogramme'}")
    if k == "legende_litterature":
        return legends(f["sovereign_id"])
    if k == "monogramme_litterature":
        return monograms(f["sovereign_id"])
    if k == "chancellerie":
        return chancery_names(f["sovereign_id"]) or DONT_KNOW.format(
            reason=f"aucun nom n'est lu au moins {f.get('min_acts', 2)} fois dans les recognitions des actes de "
                   f"{_sov().get(f['sovereign_id'], f['sovereign_id'])}")
    if k == "date_incarnation":
        return incarnation(item["act_id"])
    if k in ("lecture", "absent", "autre_temoin", "premisse"):
        return notice_reading(item)
    if k in ("citation_litt", "absent_litt"):
        return literature_source(item)
    if k == "implication":
        return implication(item)
    return None


def system_answer(item: dict, model_raw: str | None) -> dict:
    """Le système complet : sortie du modèle si la barrière la vérifie ; sinon mémoire exacte ; sinon abstention."""
    from karolin.inference.fact_gate import gate_item
    if model_raw is not None:
        g = gate_item(item, model_raw)
        if g["decision"] == "verifie":
            return {"answer": model_raw, "par": "modele_verifie", "signalements": g["signalements"]}
    m = answer(item)
    if m is not None:
        return {"answer": m, "par": "memoire_exacte", "signalements": []}
    if model_raw is not None:
        g = gate_item(item, model_raw)
        if g["decision"] == "abstention":
            return {"answer": model_raw, "par": "modele_abstention", "signalements": []}
    return {"answer": "Je ne peux pas répondre : rien de vérifiable ne sort.", "par": "abstention_barriere",
            "signalements": []}


def evaluate(answers_path: str | None = None, column: str = "int8") -> dict:
    """Tout le jeu tenu à l'écart v3. Notation INDÉPENDANTE : `l2_train.score` (réponse attendue du jeu).
    Par forme : justes, inventions (réponse donnée à une question sans réponse), abstentions à tort, autres erreurs."""
    from karolin.evaluation.gate_bench import EVAL, _l2_train
    l2 = _l2_train()
    l2.ABSTENTIONS[:] = json.loads((EVAL.parent / "MANIFEST.json").read_text(encoding="utf-8")).get("abstentions", [])
    model = {}
    if answers_path:
        for line in Path(answers_path).open(encoding="utf-8"):
            a = json.loads(line)
            model[a["id"]] = a.get(column)
    by = collections.defaultdict(collections.Counter)
    wrong = []
    for line in EVAL.open(encoding="utf-8"):
        it = json.loads(line)
        out = system_answer(it, model.get(it["id"]))
        s = l2.score(it, out["answer"])
        k = it["kind"]
        b = by[k]
        b["n"] += 1
        b["juste"] += s["ok"]
        b["invention"] += s["invention"]
        b["abstention_a_tort"] += s["false_abstention"]
        b["autre_erreur"] += (not s["ok"]) and not s["invention"] and not s["false_abstention"]
        b[out["par"]] += 1
        if not s["ok"]:
            wrong.append({"kind": k, "attendu": it["answer"][:220], "sorti": out["answer"][:220], "par": out["par"]})
    tot = collections.Counter()
    for v in by.values():
        tot.update(v)
    res = {"jeu": str(EVAL), "reponses_modele": answers_path, "total": dict(tot),
           "exactitude": round(tot["juste"] / max(1, tot["n"]), 4),
           "par_forme": {k: {**dict(v), "exactitude": round(v["juste"] / v["n"], 4)} for k, v in sorted(by.items())},
           "erreurs": wrong[:80]}
    return res


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--answers", help="sorties réelles du modèle (l2_reload_answers.jsonl ou reader --eval-v3)")
    ap.add_argument("--column", default="int8")
    a = ap.parse_args(argv)
    if a.eval:
        res = evaluate(a.answers, a.column)
        out = ROOT / "evaluation" / "results" / ("system_v3.json" if not a.answers else f"system_v3_{a.column}.json")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("total", "exactitude")}, ensure_ascii=False, indent=1))
        for k, v in res["par_forme"].items():
            print(f"{k:24s} {v['juste']:5d}/{v['n']:<5d} {v['exactitude']:.4f}  inv={v['invention']} abst={v['abstention_a_tort']} autre={v['autre_erreur']}")


if __name__ == "__main__":
    main()
