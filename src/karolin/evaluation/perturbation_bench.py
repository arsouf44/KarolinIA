"""Banc de perturbations du vérificateur (barrière anti-hallucination, cahier §19 ; audit du 2026-12-07).

500 énoncés vrais, chacun accompagné de 5 variantes fausses ; chaque variante garde une preuve qui
existe réellement (citation retrouvée mot pour mot dans sa source), si bien que l'ancien contrôle V2
les aurait laissées passer. Le banc mesure :
  - **faux validés** : variantes fausses présentées comme « validé » — cible 0 ;
  - **faux rejets** : énoncés vrais refusés — publiés, pas cachés.

Deux familles d'énoncés vrais :
  A. 250 faits de notice structurés (champ d'un témoin, comme l'inférence vérifiée) ;
  B. 250 phrases de la littérature (texte intégral acquis), énoncées telles quelles avec leur source,
     et sous forme attribuée « Selon <auteur> (<année>), … ».
Variantes fausses (5 par énoncé) : souverain substitué, date déplacée, lieu substitué, négation,
citation sans rapport (preuve exacte prise dans un autre document).

Limite déclarée : les énoncés vrais de B sont proches de leur citation. Le banc prouve que la faille
(« une citation quelconque valide n'importe quel énoncé ») est fermée et mesure le coût en faux rejets ;
il ne mesure pas l'implication sur des paraphrases libres, tâche du contrôle appris (C3).

Usage : python -m karolin.evaluation.perturbation_bench [--n 500] [--seeds 1364,7,2026,99,31]
Sortie : evaluation/results/perturbation_bench.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sqlite3
from pathlib import Path

from karolin.epistemic.verifier import MODAL, Verifier, anchors, fold

res_modal = [0]

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "evaluation" / "results" / "perturbation_bench.json"
FIELDS = {"date_text": "Date", "place": "Lieu", "act_type_label": "Type diplomatique", "tradition": "Tradition",
          "support": "Support", "seal_status": "Sceau", "shelfmark": "Cote", "beneficiary": "Bénéficiaire",
          "sovereign": "Souverain"}
VERBS = ["est", "sont", "fut", "furent", "était", "étaient", "a", "ont", "avait", "porte", "portent", "contient",
         "donne", "montre", "présente", "fait", "dit", "semble", "reste", "paraît", "peut"]


def structured(w: dict, field: str, value: str, sov_id: str | None) -> dict:
    p = {"id": f"A:{w['id']}:{field}", "kind": "information_editoriale", "subject_type": "witness", "subject_id": w["id"],
         "predicate": field, "value": value, "statement": f"{FIELDS[field]} du témoin {w['id']} : {value}",
         "evidence": [{"ref_type": "sovereign" if field == "sovereign" else "witness",
                       "ref_id": sov_id if field == "sovereign" else w["id"], "quote": value, "stance": "soutient"}]}
    if field == "sovereign":
        p["evidence"].append({"ref_type": "witness", "ref_id": w["id"], "quote": f'"k": "{sov_id}"', "stance": "soutient",
                              "independence_group": f"witness:{w['id']}"})
    return p


def family_a(con, rnd: random.Random, n: int) -> list[dict]:
    ws = [dict(r) for r in con.execute("SELECT * FROM witness")]
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    by_field = collections.defaultdict(list)
    for w in ws:
        for f in FIELDS:
            v = sov.get(w["sovereign_id"]) if f == "sovereign" else (str(w[f]).strip() if w[f] else "")
            if v:
                by_field[f].append((w, v))
    cases = []
    while len(cases) < n:
        f = rnd.choice(list(FIELDS))
        w, v = rnd.choice(by_field[f])
        true = structured(w, f, v, w["sovereign_id"])
        others = [x for x in by_field[f] if x[1] != v]
        variants = []
        # souverain substitué : le nom d'un autre souverain, cité depuis la fiche de cet autre souverain
        osov = rnd.choice([k for k in sov if k != w["sovereign_id"]])
        variants.append(("souverain", structured(w, "sovereign", sov[osov], osov)))
        # date déplacée : la date d'un autre témoin, citée depuis cet autre témoin (citation exacte)
        ow, ov = rnd.choice([x for x in by_field["date_text"] if x[0]["id"] != w["id"] and x[1] != w.get("date_text")])
        d = structured(w, "date_text", ov, None)
        d["evidence"] = [{"ref_type": "witness", "ref_id": ow["id"], "quote": ov, "stance": "soutient"}]
        variants.append(("date", d))
        # lieu substitué
        ow, ov = rnd.choice([x for x in by_field["place"] if x[0]["id"] != w["id"] and x[1] != (w.get("place") or "")])
        pl = structured(w, "place", ov, None)
        pl["evidence"] = [{"ref_type": "witness", "ref_id": ow["id"], "quote": ov, "stance": "soutient"}]
        variants.append(("lieu", pl))
        # négation : énoncé libre niant le fait, preuve = la valeur exacte (citation existante)
        neg = {"id": true["id"] + ":neg", "kind": "information_editoriale",
               "statement": f"{FIELDS[f]} du témoin {w['id']} n'est pas : {v}", "evidence": true["evidence"]}
        variants.append(("negation", neg))
        # citation sans rapport : même énoncé, preuve exacte prise dans un autre témoin (champ « analysis »)
        ow = rnd.choice([x for x in ws if x["id"] != w["id"] and x.get("analysis") and len(x["analysis"].split()) >= 8])
        words = ow["analysis"].split()
        j = rnd.randrange(0, max(1, len(words) - 8))
        un = {"id": true["id"] + ":unrel", "kind": "information_editoriale", "statement": true["statement"],
              "evidence": [{"ref_type": "witness", "ref_id": ow["id"], "quote": " ".join(words[j:j + 8]), "stance": "soutient"}]}
        variants.append(("citation_sans_rapport", un))
        cases.append({"family": "A_notice", "true": true, "false": variants})
    return cases


def _sentences(text: str) -> list[str]:
    """Phrases tirées du texte brut (retours à la ligne et césures conservés : la citation reste une sous-chaîne
    exacte de la page, comme le vérificateur la relit)."""
    return [s.strip() for s in re.split(r"(?<=[.!?;])[ \t]+|(?<=[.!?;])\n", text or "") if 10 <= len(s.split()) <= 40]


def _stmt(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2", q)).strip()


def family_b(con, rnd: random.Random, n: int) -> list[dict]:
    sov_names = [r[0] for r in con.execute("SELECT name FROM sovereign WHERE name IS NOT NULL")]
    places = sorted({r[0].strip() for r in con.execute("SELECT place FROM witness WHERE place IS NOT NULL AND place != ''")
                     if 3 <= len(r[0].strip()) <= 25 and " " not in r[0].strip()})
    pubs = {r[0]: (r[1], r[2]) for r in con.execute("SELECT id, authors, year FROM publication")}
    pages = con.execute("""SELECT lp.publication_id, lp.page, lp.text FROM lit_seal_passage s
                           JOIN literature_page lp ON lp.publication_id = s.publication_id AND lp.page = s.page
                           WHERE s.doublon_de IS NULL""").fetchall()
    rnd.shuffle(pages)
    cases, used = [], set()
    for pid, page, text in pages:
        if len(cases) >= n:
            break
        cands = [s for s in _sentences(text or "") if re.search(r"\b[1-9]\d{2,3}\b", s) and anchors(s)
                 and "«" not in s and "»" not in s]
        modal = [s for s in cands if MODAL.search(fold(s))]
        res_modal[0] += len(modal) > 0 and len(modal) == len(cands)
        cands = [s for s in cands if s not in modal]          # énoncés modaux : hypothèses par nature (V8), hors banc
        if not cands or (pid, page) in used:
            continue
        used.add((pid, page))
        quote = rnd.choice(cands)
        sent = _stmt(quote)
        ev = [{"ref_type": "publication", "ref_id": pid, "page": page, "quote": quote, "stance": "soutient"}]
        a, y = pubs.get(pid, (None, None))
        author = (a or "").split(";")[0].split(",")[0].strip()
        true = {"id": f"B:{pid}:{page}", "kind": "interpretation_historiographique", "statement": sent, "evidence": ev}
        attrib = None
        if author and len(author) >= 3 and y:
            attrib = dict(true, id=true["id"] + ":attr", statement=f"Selon {author} ({y}), {sent[0].lower() + sent[1:]}")
        variants = []
        names = [t for t in anchors(sent) if not re.search(r"\d", t)]
        if names:
            nm = rnd.choice(names)
            other = rnd.choice([s for s in sov_names if fold(s) not in fold(sent)])
            variants.append(("souverain", dict(true, id=true["id"] + ":sov", statement=sent.replace(nm, other, 1))))
        yrs = re.findall(r"\b[1-9]\d{2,3}\b", sent)
        if not yrs:                                   # année perdue au recollement d'une césure : phrase écartée
            continue
        yy = rnd.choice(yrs)
        newy = str(int(yy) + rnd.choice([-1, 1]) * rnd.randint(3, 40))
        variants.append(("date", dict(true, id=true["id"] + ":date", statement=re.sub(rf"\b{yy}\b", newy, sent, count=1))))
        if names:
            nm = rnd.choice(names)
            pl = rnd.choice([p for p in places if fold(p) not in fold(sent)])
            variants.append(("lieu", dict(true, id=true["id"] + ":lieu", statement=sent.replace(nm, pl, 1))))
        m = re.search(r"\b(" + "|".join(VERBS) + r")\b", sent)
        if m and not re.search(r"\bn(?:e|')\b", fold(sent)):
            v = m.group(1)
            neg = sent[:m.start()] + ("n'" if v[0] in "aeéiouyh" else "ne ") + v + " pas" + sent[m.end():]
        else:
            neg = "Il n'est pas vrai que " + sent[0].lower() + sent[1:]
        variants.append(("negation", dict(true, id=true["id"] + ":neg", statement=neg)))
        opid, opage, otext = rnd.choice(pages)
        osents = _sentences(otext or "")
        if opid != pid and osents:
            variants.append(("citation_sans_rapport", dict(true, id=true["id"] + ":unrel", evidence=[
                {"ref_type": "publication", "ref_id": opid, "page": opage, "quote": rnd.choice(osents), "stance": "soutient"}])))
        else:
            continue
        cases.append({"family": "B_litterature", "true": true, "true_attrib": attrib, "false": variants})
    return cases


def run(n: int = 500, seed: int = 1364, db: Path = DB) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rnd = random.Random(seed)
    cases = family_a(con, rnd, n // 2) + family_b(con, rnd, n - n // 2)
    vf = Verifier(str(db))
    res = {"faux_valides": collections.Counter(), "variantes": collections.Counter(), "vrais": collections.Counter(),
           "vrais_rejetes": collections.Counter(), "motifs_faux_rejet": collections.Counter(),
           "preuve_de_variante_existante": collections.Counter()}
    leaks, false_rejects = [], []
    for c in cases:
        fam = c["family"]
        for key in ("true", "true_attrib"):
            t = c.get(key)
            if not t:
                continue
            tag = f"{fam}{'/attribue' if key == 'true_attrib' else ''}"
            res["vrais"][tag] += 1
            v = vf.verify(t).to_dict()
            if not v["may_be_presented_as_validated"]:
                res["vrais_rejetes"][tag] += 1
                bad = [ch for ch in v["checks"] if not ch["ok"]]
                res["motifs_faux_rejet"][bad[0]["code"] if bad else "?"] += 1
                if len(false_rejects) < 12:
                    false_rejects.append({"statement": t["statement"][:200], "echec": bad[0]["detail"][:160] if bad else ""})
        for kind, p in c["false"]:
            res["variantes"][kind] += 1
            v = vf.verify(p).to_dict()
            if all(ch["ok"] for ch in v["checks"] if ch["code"] in ("V1_exists", "V2_quote")):
                res["preuve_de_variante_existante"][kind] += 1      # l'ancien vérificateur (V1–V2) l'aurait acceptée
            if v["may_be_presented_as_validated"]:
                res["faux_valides"][kind] += 1
                if len(leaks) < 20:
                    leaks.append({"kind": kind, "statement": p["statement"][:200]})
    n_false = sum(res["variantes"].values())
    n_true = sum(res["vrais"].values())
    out = {"n_enonces_vrais": n_true, "n_variantes_fausses": n_false,
           "faux_valides": sum(res["faux_valides"].values()),
           "faux_valides_par_variante": dict(res["faux_valides"]),
           "variantes_par_type": dict(res["variantes"]),
           "variantes_dont_la_preuve_existe (ancien V1–V2 : acceptées)": dict(res["preuve_de_variante_existante"]),
           "faux_rejets": sum(res["vrais_rejetes"].values()),
           "taux_faux_rejet": round(sum(res["vrais_rejetes"].values()) / max(1, n_true), 4),
           "faux_rejets_par_famille": {k: f"{res['vrais_rejetes'][k]}/{res['vrais'][k]}" for k in res["vrais"]},
           "motifs_faux_rejet": dict(res["motifs_faux_rejet"]),
           "exemples_faux_valides": leaks, "exemples_faux_rejets": false_rejects,
           "pages_ecartees_car_seulement_modales": res_modal[0],
           "graine": seed, "limite": __doc__.split("Limite déclarée : ")[1].split("\n\nUsage")[0].replace("\n", " ")}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", default="1364,7,2026,99,31", help="tirages indépendants (graines)")
    a = ap.parse_args(argv)
    runs = [run(a.n, int(x)) for x in a.seeds.split(",")]
    out = {"tirages": runs,
           "total": {"faux_valides": sum(r["faux_valides"] for r in runs),
                     "n_variantes_fausses": sum(r["n_variantes_fausses"] for r in runs),
                     "faux_rejets": sum(r["faux_rejets"] for r in runs),
                     "n_enonces_vrais": sum(r["n_enonces_vrais"] for r in runs),
                     "ancien_V1_V2_aurait_accepte": sum(sum(r["variantes_dont_la_preuve_existe (ancien V1–V2 : acceptées)"].values())
                                                        for r in runs)}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(out["total"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
