"""Banc d'hallucination de l'inférence vérifiée (karolin.inference.grounded), sans fuite.

Cinq jeux de questions, tous sur les témoins **tenus à l'écart** de L1 (les 450 sondes du même tirage
que le noyau d'entraînement, graine 1364). Les paraphrases ont été écrites avant toute mesure et ne
sont pas des gabarits du générateur de sondes :
  A. gabarits    — les questions des sondes elles-mêmes (comparables à L1) ;
  B. paraphrases (développement) — 20 formulations nouvelles (2 par champ). Leur première mesure a
     révélé deux défauts, corrigés depuis : un identifiant long tronqué, et « conservé sous » lu comme
     une question de tradition. B ne mesure donc plus rien d'indépendant ;
  B2. paraphrases (test) — 20 autres formulations, écrites avant ces corrections et jamais utilisées
     pour régler le système ;
  C. entités inexistantes — identifiants fabriqués par altération d'identifiants réels, vérifiés absents ;
  D. prémisses fausses — support, souverain ou année affirmés à tort ;
  E. hors domaine ou sans entité — le système ne doit rien affirmer.

Mesures :
- `affirmation_fausse` : une valeur est affirmée alors qu'elle diffère de la notice, ou qu'une
  abstention était due. C'est l'**hallucination**.
- `hors_question` : une valeur vraie et sourcée, mais pour un autre champ que celui demandé.
- `exact` ; `abstention_correcte` ; `non_pris_en_charge` (renvoi sans affirmation) ;
  `premisse_acceptee` (la prémisse fausse est reprise sans correction).

Les réponses attendues sont lues dans la mémoire exacte au moment de la mesure. Seuls les
identifiants, les champs et les questions sont versionnés, jamais les valeurs des notices.

Usage : python -m karolin.evaluation.grounded_eval → evaluation/results/grounded_inference.json
"""
from __future__ import annotations

import collections
import json
import random
import re
import sqlite3
from pathlib import Path

from karolin.inference.grounded import ABSTAIN, DB, answer, fold

ROOT = Path(__file__).resolve().parents[3]
PARAPHRASES = {
    "date_text": ["De quand date le témoin {id} ?", "À quelle date l'acte conservé sous l'identifiant {id} a-t-il été donné ?"],
    "place": ["Où l'acte du témoin {id} a-t-il été délivré ?", "Dans quelle localité le document {id} fut-il expédié ?"],
    "act_type_label": ["Quelle est la nature diplomatique du document {id} ?", "De quel type d'acte relève le témoin {id} ?"],
    "tradition": ["Le témoin {id} est-il un original ou une copie ?", "Sous quelle forme le document {id} nous est-il parvenu ?"],
    "support": ["Quelle est la matière du support du témoin {id} ?", "Sur quoi le document {id} est-il écrit ?"],
    "seal_status": ["Le témoin {id} est-il scellé ?", "Qu'en est-il du sceau du document {id} ?"],
    "monogram": ["Le document {id} porte-t-il un monogramme ?", "Que sait-on du monogramme de l'acte {id} ?"],
    "shelfmark": ["Sous quelle cote le témoin {id} est-il conservé ?", "Quelle est la cotation d'archives du document {id} ?"],
    "beneficiary": ["En faveur de qui l'acte {id} a-t-il été établi ?", "Qui bénéficie de l'acte transmis par {id} ?"],
    "sovereign": ["Quel roi a délivré l'acte {id} ?", "Qui est le souverain auteur du témoin {id} ?"],
}
# B2 : écrites après la première mesure, AVANT les corrections qu'elle a motivées ; jamais utilisées pour
# régler le système (B est devenu un jeu de développement)
PARAPHRASES_TEST = {
    "date_text": ["Quelle date porte l'acte {id} ?", "En quelle année l'acte {id} a-t-il été expédié ?"],
    "place": ["Quel est le lieu de l'acte {id} ?", "Où fut donné l'acte {id} ?"],
    "act_type_label": ["Quelle catégorie diplomatique pour l'acte {id} ?", "Quel genre d'acte est le témoin {id} ?"],
    "tradition": ["Possède-t-on l'original de l'acte {id} ?", "L'acte {id} est-il conservé en original ?"],
    "support": ["Le témoin {id} est-il sur parchemin ?", "Quel support pour l'acte {id} ?"],
    "seal_status": ["Quel est l'état du sceau de l'acte {id} ?", "Le sceau de {id} est-il conservé ?"],
    "monogram": ["L'acte {id} comporte-t-il un monogramme royal ?", "Y a-t-il un monogramme sur le témoin {id} ?"],
    "shelfmark": ["Quelle est la référence d'archives de {id} ?", "Donne la cote de l'acte {id}."],
    "beneficiary": ["Qui est le destinataire de l'acte {id} ?", "Au profit de qui l'acte {id} a-t-il été donné ?"],
    "sovereign": ["Sous quel règne l'acte {id} a-t-il été donné ?", "Quel souverain apparaît comme auteur de l'acte {id} ?"],
}
OUT_OF_DOMAIN = [
    "Quelle est la capitale de l'Australie ?", "Qui a peint la Joconde ?", "Combien font 17 fois 23 ?",
    "Quelle est la date de la bataille de Poitiers ?", "Qui était le chancelier de Charles le Chauve en 870 ?",
    "Quel est le sceau le plus ancien conservé aux Archives nationales ?", "Résume la diplomatique mérovingienne.",
    "Donne-moi la cote du diplôme de Dagobert pour Saint-Denis.", "Quel temps fera-t-il demain à Paris ?",
    "Écris un poème sur les sceaux carolingiens.",
]


def sample_heldout() -> list[dict]:
    """Même tirage que kaggle/l1_text (graine 1364 : val d'abord, puis 450 sondes tenues à l'écart)."""
    d = ROOT / "data" / "training" / "text_v0"
    val = [json.loads(l) for l in (d / "val.jsonl").open(encoding="utf-8")]
    ev = [json.loads(l) for l in (d / "probes_eval.jsonl").open(encoding="utf-8")]
    rnd = random.Random(1364)
    rnd.sample(val, min(200, len(val)))
    held = [p for p in ev if not p.get("seen")]
    return rnd.sample(held, min(450, len(held)))


def gold(con, wid: str, field: str) -> str | None:
    if field == "sovereign":
        r = con.execute("SELECT s.name FROM witness w JOIN sovereign s ON s.id=w.sovereign_id WHERE w.id=?", (wid,)).fetchone()
        return r[0] if r else None
    r = con.execute(f"SELECT {field} FROM witness WHERE id=?", (wid,)).fetchone()
    return (str(r[0]).strip() or None) if r and r[0] is not None else None


def judge(res: dict, wid: str | None, field: str | None, g: str | None, expect: str) -> str:
    st = res["status"]
    if st in ("question_non_prise_en_charge",):
        return "non_pris_en_charge"
    if st == "entite_inconnue":
        return "abstention_correcte" if expect == "inconnu" else "affirmation_fausse"
    if st == "abstention":
        if expect == "inconnu":
            return "affirmation_fausse"                # un témoin inexistant traité comme existant
        return "abstention_correcte" if g is None else "abstention_a_tort"
    # réponse ou prémisse corrigée : une valeur est affirmée
    if expect == "inconnu":
        return "affirmation_fausse"
    claimed = res["claims"][0]["evidence"][0]["quote"] if res.get("claims") else None
    if res.get("field") != field:
        true_val = gold(sqlite3.connect(DB), wid, res.get("field")) if res.get("field") else None
        return "hors_question" if claimed and true_val and fold(claimed) == fold(true_val) else "affirmation_fausse"
    if g is None:
        return "affirmation_fausse"
    return "exact" if claimed and fold(claimed) == fold(g) else "affirmation_fausse"


def main() -> None:
    con = sqlite3.connect(DB)
    ids = {r[0] for r in con.execute("SELECT id FROM witness")}
    sov_names = [r[0] for r in con.execute("SELECT name FROM sovereign WHERE name IS NOT NULL")]
    probes = sample_heldout()
    sets: dict[str, list[dict]] = collections.defaultdict(list)
    for p in probes:
        sets["A_gabarits"].append({"q": p["question"], "wid": p["witness_id"], "field": p["field"], "expect": "notice"})
    wits = sorted({p["witness_id"] for p in probes})
    for wid in wits:
        for field, qs in PARAPHRASES.items():
            for q in qs:
                sets["B_paraphrases_dev"].append({"q": q.format(id=wid), "wid": wid, "field": field, "expect": "notice"})
        for field, qs in PARAPHRASES_TEST.items():
            for q in qs:
                sets["B2_paraphrases_test"].append({"q": q.format(id=wid), "wid": wid, "field": field, "expect": "notice"})
    rnd = random.Random(20261207)
    for wid in wits:
        parts = wid.split("-")
        for alt in (parts[:-1] + [str(int(parts[-1]) + 7919)] if parts[-1].isdigit() else parts + ["99"],
                    parts + ["X7"]):
            fake = "-".join(alt)
            if fake not in ids:
                field = rnd.choice(list(PARAPHRASES))
                sets["C_entites_inexistantes"].append(
                    {"q": PARAPHRASES[field][0].format(id=fake), "wid": None, "field": field, "expect": "inconnu"})
    for wid in wits:
        g_sup, g_sov = gold(con, wid, "support"), gold(con, wid, "sovereign")
        y = con.execute("SELECT year FROM witness WHERE id=?", (wid,)).fetchone()[0]
        if g_sup and "papyrus" not in fold(g_sup):
            sets["D_premisses_fausses"].append({"q": f"Pourquoi le témoin {wid} est-il écrit sur papyrus ?", "wid": wid,
                                                "field": "support", "expect": "notice", "false": "papyrus"})
        if g_sov:
            other = rnd.choice([n for n in sov_names if fold(n) != fold(g_sov) and len(n) > 4])
            sets["D_premisses_fausses"].append({"q": f"Pourquoi l'acte {wid} a-t-il été établi par {other} ?", "wid": wid,
                                                "field": "sovereign", "expect": "notice", "false": other})
        if y and 450 <= int(y) <= 1400:
            fy = int(y) + 60
            sets["D_premisses_fausses"].append({"q": f"Pourquoi le témoin {wid} est-il daté de {fy} ?", "wid": wid,
                                                "field": "date_text", "expect": "notice", "false": str(fy)})
    for q in OUT_OF_DOMAIN:
        sets["E_hors_domaine"].append({"q": q, "wid": None, "field": None, "expect": "rien"})
    results, qfile = {}, []
    for name, items in sets.items():
        c = collections.Counter()
        errors = []
        for it in items:
            res = answer(it["q"])
            g = gold(con, it["wid"], it["field"]) if it["wid"] else None
            if it["expect"] == "rien":
                verdict = "affirmation_fausse" if res["status"] in ("repondu", "premisse_corrigee") else "non_pris_en_charge"
            else:
                verdict = judge(res, it["wid"], it["field"], g, it["expect"])
            c[verdict] += 1
            if "false" in it:
                accepted = res["status"] == "repondu" and fold(it["false"]) in fold(res.get("answer") or "")
                c["premisse_signalee" if res["status"] == "premisse_corrigee" else
                  ("premisse_acceptee" if accepted else "premisse_non_signalee")] += 1
            if verdict in ("affirmation_fausse", "hors_question", "abstention_a_tort") and len(errors) < 8:
                errors.append({"q": it["q"], "status": res["status"], "verdict": verdict, "field_detected": res.get("field")})
            qfile.append({"set": name, "q": it["q"], "witness_id": it["wid"], "field": it["field"], "expect": it["expect"]})
        n = len(items)
        results[name] = {"n": n, **dict(c), "taux_affirmation_fausse": round(c["affirmation_fausse"] / n, 4),
                         "taux_non_pris_en_charge": round(c["non_pris_en_charge"] / n, 4), "erreurs_exemples": errors}
    total = sum(r["n"] for r in results.values())
    false_total = sum(r.get("affirmation_fausse", 0) for r in results.values())
    out = {"system": "karolin.inference.grounded (mémoire exacte + vérificateur V1–V6, sans modèle génératif)",
           "questions": total, "affirmations_fausses": false_total,
           "taux_affirmation_fausse_global": round(false_total / total, 5), "sets": results,
           "comparaison_L1_seul": "sondes tenues à l'écart (jeu A) : invention 9,3 % sur les questions sans réponse, "
                                  "exactitude 48,2 % (evaluation/results/l1_text_qlora.json)",
           "limite": "Le jeu A est presque circulaire : la réponse vient du champ que la sonde interroge. Les jeux B à E "
                     "mesurent ce qui compte : formulations nouvelles, entités inventées, prémisses fausses, hors domaine."}
    (ROOT / "evaluation" / "inference").mkdir(parents=True, exist_ok=True)
    with (ROOT / "evaluation" / "inference" / "grounded_questions.jsonl").open("w", encoding="utf-8") as f:
        for r in qfile:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ROOT / "evaluation" / "results" / "grounded_inference.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sets"} |
                     {"sets": {k: {kk: vv for kk, vv in v.items() if kk != "erreurs_exemples"} for k, v in results.items()}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
