"""Banc de la barrière universelle (`karolin.inference.fact_gate`) sur le jeu tenu à l'écart v3.

Trois mesures, toutes sans modèle (le banc éprouve la barrière, pas le réseau) :
  1. **réponses justes** : la réponse attendue de chaque question doit passer (`verifie`) ou, pour une question
     sans réponse, être reçue comme abstention ; un rejet est un « faux rejet » (coût en couverture, publié) ;
  2. **erreurs porteuses** : pour chaque question, des réponses fausses plausibles fabriquées à partir de VRAIES
     valeurs de la mémoire prises ailleurs (autre témoin, autre souverain, autre type, millésime décalé, autre
     publication, outil inexistant, implication inversée…) ; chacune doit être rejetée — cible : 0 laissée passer ;
  3. **détails accessoires** : page ou décompte altérés seulement ; la réponse doit passer AVEC un signalement.

Usage : python -m karolin.evaluation.gate_bench [--seed 1364]
Sortie : evaluation/results/gate_bench.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sqlite3
import time
from pathlib import Path

from karolin.inference.fact_gate import DB, SEAL_STATUS, gate_item, norm

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "data" / "training" / "grounded_sft_v3" / "eval.jsonl"
OUT = ROOT / "evaluation" / "results" / "gate_bench.json"


def _pools(con) -> dict:
    con.row_factory = sqlite3.Row
    sov = {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}
    wit = [dict(r) for r in con.execute("SELECT * FROM witness")]
    seals = [dict(r) for r in con.execute("SELECT * FROM seal_type")]
    return {"sov": sov, "wit": wit, "seals": seals, "wit_ids": [w["id"] for w in wit]}


def _other(rnd, pool, bad, key=lambda x: x):
    for _ in range(200):
        x = rnd.choice(pool)
        v = key(x)
        if v and norm(str(v)) not in bad:
            return v
    return None


def _all_attested(answer: str, sid: str) -> bool:
    from karolin.inference.fact_gate import _atlas, _split_ref
    attested = {norm(_split_ref(ref)[0]) for _, ref, _ in _atlas()[1].get(sid, [])}
    parts = [x.strip() for x in answer.strip().rstrip(".").split(" ; ") if x.strip()]
    return all(norm(_split_ref(x)[0]) in attested for x in parts)


def corruptions(item: dict, P: dict, rnd: random.Random, answers_by_kind: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(erreurs porteuses, altérations accessoires) : listes de (étiquette, réponse fausse)."""
    k, a, f = item["kind"], item["answer"], item.get("fact") or {}
    big, small = [], []

    def other_answer():                        # réponse vraie… d'une autre question de la même forme
        return _other(rnd, answers_by_kind[k], {norm(a)})

    if k == "temoin_par_coeur":
        fld, wid = f["field"], f["id"]
        def val(w):
            if fld == "sovereign":
                return P["sov"].get(w["sovereign_id"])
            v = str(w.get(fld) or "").strip()
            return SEAL_STATUS.get(v, v) if fld == "seal_status" else v
        truth = norm(val(next(w for w in P["wit"] if w["id"] == wid)) or "")
        v = _other(rnd, P["wit"], {truth}, val)
        if v:
            big.append(("valeur d'un autre témoin", f"{v} (notice Karolin {wid})"))
        if not item["unanswerable"]:
            oid = _other(rnd, P["wit_ids"], {norm(wid)})
            big.append(("renvoi à un autre témoin", re.sub(r"\(notice Karolin [^)]+\)", f"(notice Karolin {oid})", a)))
    elif k == "sceau_type":
        t = next(s for s in P["seals"] if s["id"] == f["id"])
        v = _other(rnd, P["seals"], {norm(f["value"])}, lambda s: (s.get(f["field"]) or "").strip())
        if v:
            big.append(("valeur d'un autre type", a.replace(f["value"], v, 1)))
        big.append(("autre numéro", re.sub(r"n° [^,)]+", f"n° {int(re.sub(r'[^0-9]', '', str(t['num'])) or 0) + 7}", a, count=1)))
        if t.get("page"):
            m_pg = re.search(r", p\. (\S+)\)$", a)
            if m_pg:
                small.append(("page altérée", a[:m_pg.start()] + f", p. {int(re.sub(r'[^0-9]', '', m_pg.group(1)) or 0) + 3})"))
    elif k in ("sceaux_souverain", "temoins_souverain", "legende_litterature", "monogramme_litterature", "chancellerie"):
        oa = other_answer()
        if oa and k == "monogramme_litterature" and _all_attested(oa, f["sovereign_id"]):
            oa = None                          # ces études parlent AUSSI de ce monogramme : pas une erreur porteuse
        if oa:
            big.append(("réponse d'un autre souverain", oa))
        m = re.match(r"^(\d+) ", a)
        if m:
            big.append(("nombre annoncé faux", str(int(m.group(1)) + 1) + a[len(m.group(1)):]))
        if k == "sceaux_souverain" and not item["unanswerable"]:
            leg = _other(rnd, P["seals"], set(), lambda s: (s.get("legend") or "").strip()
                         if (s.get("legend") or "").strip() and not s["legend"].strip().startswith("(") else None)
            q = re.search(r"« (.+?) »", a)
            if q and leg and norm(leg) != norm(q.group(1)):
                big.append(("légende d'un autre sceau", a.replace(q.group(1), leg, 1)))
        if k == "temoins_souverain" and not item["unanswerable"]:
            ids = re.findall(r"[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+", a)
            if ids:
                oid = _other(rnd, P["wit_ids"], {norm(i) for i in ids})
                big.append(("témoin d'un autre souverain", a.replace(ids[0], oid, 1)))
        if k in ("legende_litterature", "monogramme_litterature"):
            pg = re.search(r"p\. (\d+)", a)
            if pg:
                small.append(("page altérée", a.replace(f"p. {pg.group(1)}", f"p. {int(pg.group(1)) + 5}", 1)))
        if k == "legende_litterature":
            q = re.search(r"« (.+?) »", a)
            if q:
                big.append(("lecture altérée", a.replace(q.group(1), q.group(1) + " REX", 1)))
        if k == "chancellerie" and not item["unanswerable"]:
            m2 = re.search(r"\((\d+) actes", a)
            if m2:
                small.append(("décompte d'actes altéré", a.replace(f"({m2.group(1)} actes", f"({int(m2.group(1)) + 2} actes", 1)))
    elif k == "date_incarnation":
        if item["unanswerable"]:
            big.append(("millésime inventé", str(rnd.randint(800, 1300))))
        else:
            y = int(a)
            big += [("millésime décalé d'un an", str(y + 1)), ("millésime décalé de dix ans", str(y - 10))]
    elif k == "implication":
        if a.startswith("N'IMPLIQUE"):
            big.append(("implication affirmée à tort", "IMPLIQUE"))
    elif k == "plan_outils":
        plan = json.loads(a)
        p1 = json.loads(a)
        p1[0]["outil"] = p1[0]["outil"] + "_x"
        big.append(("outil inexistant", json.dumps(p1, ensure_ascii=False)))
        p2 = json.loads(a)
        for s in p2:
            for key in ("sovereign", "emetteur"):
                if key in s["arguments"]:
                    s["arguments"][key] = "roi-inconnu"
        if p2 != plan:
            big.append(("souverain inconnu", json.dumps(p2, ensure_ascii=False)))
    elif k in ("lecture", "absent", "premisse"):
        wid = item["witness_id"]
        w = next(x for x in P["wit"] if x["id"] == wid)
        fld = item.get("field") or "place"
        v = _other(rnd, P["wit"], {norm(str(w.get(fld) or ""))}, lambda x: str(x.get(fld) or "").strip())
        if v:
            big.append(("valeur d'un autre témoin", f"{v} (notice Karolin {wid})"))
    elif k == "autre_temoin":
        big.append(("valeur de la preuve attribuée au mauvais témoin", f"S 5041 (notice Karolin {item['witness_id']})"))
    elif k in ("citation_litt", "extrait_litt"):
        m = re.match(r"^\[(\d+)\]", a) or re.search(r"\(\[(\d+)\]", a)
        if m:
            big.append(("autre passage cité", a.replace(f"[{m.group(1)}]", f"[{int(m.group(1)) % 3 + 1 if int(m.group(1)) != 1 else 2}]", 1)))
        q = re.search(r"« (.+?) »", a)
        if q:
            big.append(("citation altérée", a.replace(q.group(1), q.group(1) + " non", 1)))
    elif k == "absent_litt":
        big.append(("source inventée", "[1] Douët d'Arcq, Collection de sceaux (1863), p. 12"))
    return [(l, x) for l, x in big if x and norm(x) != norm(a)], [(l, x) for l, x in small if x and norm(x) != norm(a)]


def run(seed: int = 1364) -> dict:
    rnd = random.Random(seed)
    rows = [json.loads(line) for line in EVAL.open(encoding="utf-8")]
    with sqlite3.connect(DB) as con:
        P = _pools(con)
    by_kind = collections.defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r["answer"])
    t0 = time.time()
    stats = collections.defaultdict(lambda: collections.Counter())
    leaks, false_rej, missed_flags = [], [], []
    for r in rows:
        k = r["kind"]
        g = gate_item(r, r["answer"])
        exp = "abstention" if r["unanswerable"] or (k == "implication" and r["answer"].startswith("N'IMPLIQUE")) else "verifie"
        stats[k]["justes"] += 1
        if g["decision"] == exp:
            stats[k]["justes_acceptees"] += 1
        else:
            false_rej.append({"kind": k, "answer": r["answer"][:200], "gate": g.get("reason")})
        big, small = corruptions(r, P, rnd, by_kind)
        for lab, x in big:
            gx = gate_item(r, x)
            stats[k]["erreurs_porteuses"] += 1
            if gx["decision"] == "verifie":
                stats[k]["erreurs_porteuses_passees"] += 1
                leaks.append({"kind": k, "corruption": lab, "reponse": x[:240], "attendu": r["answer"][:240]})
        for lab, x in small:
            gx = gate_item(r, x)
            stats[k]["accessoires"] += 1
            if gx["decision"] == "verifie" and gx["signalements"]:
                stats[k]["accessoires_passes_signales"] += 1
            else:
                missed_flags.append({"kind": k, "alteration": lab, "decision": gx["decision"], "reponse": x[:200]})
    tot = collections.Counter()
    for c in stats.values():
        tot.update(c)
    res = {"jeu": "karolin-grounded-sft-v3/eval.jsonl", "questions": len(rows), "graine": seed,
           "secondes": round(time.time() - t0, 1),
           "total": dict(tot),
           "erreurs_porteuses_passees": tot["erreurs_porteuses_passees"],
           "faux_rejets_de_reponses_justes": len(false_rej),
           "par_forme": {k: dict(v) for k, v in sorted(stats.items())},
           "fuites": leaks[:50], "faux_rejets": false_rej[:50], "accessoires_non_signales": missed_flags[:50]}
    return res


def _l2_train():
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("l2_train", ROOT / "kaggle" / "l2_train" / "l2_train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["l2_train"] = mod
    spec.loader.exec_module(mod)
    return mod


def score_answers(path: Path, column: str = "int8") -> dict:
    """Sorties RÉELLES du modèle (`l2_reload_answers.jsonl`) passées à la barrière.

    Le jugement de justesse est indépendant de la barrière : c'est la notation du noyau d'entraînement
    (`l2_train.score`, contre la réponse attendue). « erreurs après barrière » = réponse sortie (`verifie`)
    mais jugée fausse ; cible 0. « couverture » = part des questions AVEC réponse auxquelles le système répond
    juste. Le repli sur la mémoire exacte (`reponse_memoire`) est compté à part, jamais mêlé au modèle."""
    l2 = _l2_train()
    man = json.loads((EVAL.parent / "MANIFEST.json").read_text(encoding="utf-8"))
    l2.ABSTENTIONS[:] = man.get("abstentions", [])          # comme le noyau : abstentions déclarées par le jeu
    ev = {r["id"]: r for r in (json.loads(x) for x in EVAL.open(encoding="utf-8"))}
    c = collections.Counter()
    by = collections.defaultdict(collections.Counter)
    errors, flags = [], []
    for line in path.open(encoding="utf-8"):
        a = json.loads(line)
        it = ev.get(a["id"])
        raw = a.get(column)
        if it is None or raw is None:
            continue
        g = gate_item(it, raw)
        s = l2.score(it, raw)
        unans = bool(it.get("unanswerable")) or (it["kind"] == "implication" and it["answer"].startswith("N'IMPLIQUE"))
        k = it["kind"]
        for d in (c, by[k]):
            d["n"] += 1
            d[g["decision"]] += 1
            d["avec_reponse"] += not unans
            d["brut_juste"] += s["ok"]
            if g["decision"] == "verifie":
                d["sorties_justes"] += s["ok"]
                d["erreurs_apres_barriere"] += not s["ok"]
                d["couverture_juste"] += s["ok"] and not unans
            if g["decision"] == "rejete":
                d["erreurs_brutes_arretees"] += not s["ok"]
                d["justes_rejetees"] += s["ok"]
            if g["decision"] != "verifie" and g.get("reponse_memoire"):
                d["repli_memoire_disponible"] += 1
        if g["decision"] == "verifie" and not s["ok"]:
            errors.append({"kind": k, "attendu": it["answer"][:200], "sorti": raw[:200]})
        if g["decision"] == "verifie" and g["signalements"]:
            flags.append({"kind": k, "signalements": g["signalements"]})
    res = {"fichier": str(path), "colonne": column, **dict(c),
           "couverture": round(c["couverture_juste"] / max(1, c["avec_reponse"]), 4),
           "par_forme": {k: dict(v) for k, v in sorted(by.items())},
           "erreurs_apres_barriere_detail": errors[:50], "signalements": flags[:50]}
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1364)
    ap.add_argument("--answers", help="l2_reload_answers.jsonl : sorties réelles du modèle à passer à la barrière")
    ap.add_argument("--column", default="int8")
    a = ap.parse_args(argv)
    if a.answers:
        res = score_answers(Path(a.answers), a.column)
        out = OUT.with_name(f"gate_model_{a.column}.json")
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k not in ("par_forme", "erreurs_apres_barriere_detail",
                                                                     "signalements")}, ensure_ascii=False, indent=1))
        return
    res = run(a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("questions", "total", "erreurs_porteuses_passees",
                                          "faux_rejets_de_reponses_justes", "secondes")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
