"""Questions libres → réponse KAROLIN vérifiée.

Le modèle seul invente encore des références (constaté 2026-12-09 : bonne légende de Charles III, trois sources
fausses). Une question libre est donc d'abord COMPRISE : souverain(s), témoin(s), type(s) de sceau Douët d'Arcq et
ce qui est demandé (types de sceaux, légendes publiées, monogramme, témoins à sceau ou à monogramme, document de
référence, chancellerie, champ d'une notice, champ d'un type de sceau). Chaque demande devient une question de la
forme d'entraînement (mêmes consignes, même tournure), posée au modèle s'il est chargé ; sa réponse passe la
barrière universelle (`fact_gate`) et ne sort que si toutes ses affirmations porteuses sont recalculées dans la
base ; sinon c'est la mémoire exacte qui répond (`exact_memory`), avec sa source, ou l'abstention motivée.

Un nom de règne partagé (Charles III le Simple / le Gros, Louis IV d'Outremer / l'Enfant…) sans épithète donne
la réponse pour chacun, nommément. Une question que rien ne permet de comprendre est déclarée telle : la sortie du
modèle est alors montrée comme NON VÉRIFIÉE, jamais comme une réponse KAROLIN.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from functools import lru_cache

from karolin.training.sft_v3 import (DB, DONT_KNOW, T_CHANC, T_LIT_LEG, T_LIT_MONO, T_SEAL, T_SOV_SEALS, T_SOV_WIT,
                                     T_WIT, prompt_cb)

# épithètes et surnoms : (identifiant, forme cherchée dans la question, déjà repliée)
ALIASES = [
    ("charles3", "charles iii le simple"), ("charles3", "charles le simple"),
    ("charles-gros", "charles iii le gros"), ("charles-gros", "charles le gros"),
    ("louis4", "louis iv d'outremer"), ("louis4", "louis d'outremer"), ("louis4", "louis iv d outremer"),
    ("louis-enfant", "louis iv l'enfant"), ("louis-enfant", "louis l'enfant"), ("louis-enfant", "louis iv l enfant"),
    ("louis2", "louis ii le begue"), ("louis2", "louis le begue"),
    ("louis2-it", "louis ii d'italie"), ("louis2-it", "louis ii le jeune"),
    ("louis-jeune", "louis iii le jeune"), ("louis3", "louis iii de france"),
    ("charles2", "charles le chauve"), ("charles2", "charles ii le chauve"),
    ("louis1", "louis le pieux"), ("louis1", "louis le debonnaire"), ("louis1", "louis ier le pieux"),
    ("charlemagne", "charles le grand"), ("charlemagne", "charles ier le grand"),
    ("louis6", "louis vi le gros"), ("louis6", "louis le gros"), ("louis7", "louis vii le jeune"),
    ("hugues", "hugues capet"), ("pepin", "pepin le bref"), ("robert2", "robert le pieux"),
    ("l1", "philippe auguste"), ("l3", "saint louis"), ("l5", "philippe le bel"),
]
WITNESS_FIELDS = [  # (motif dans la question, champ) — le premier qui correspond l'emporte
    (r"\bsceau", "seal_status"), (r"monogramme", "monogram"), (r"\bcote\b", "shelfmark"),
    (r"benefici|profite|en faveur", "beneficiary"), (r"categorie|type diplomatique|type d'acte|sorte d'acte", "act_type_label"),
    (r"tradition|original|copie", "tradition"), (r"support|matiere|ecrit sur|sur quoi", "support"),
    (r"souverain|\broi\b|auteur|qui a donne", "sovereign"), (r"\bou\b|lieu|delivre|donne a", "place"),
    (r"\bdate|quand|annee", "date_text"),
]
SEAL_FIELDS = [
    (r"legende|lit-on autour", "legend"), (r"forme|dimension|taille|module", "form_dim"),
    (r"conserv|provien|empreinte", "conservation"), (r"annee|periode|date", "years"),
    (r"nature|\btype\b|sorte", "type"), (r"note|commentaire", "note"),
    (r"descri|represent|image", "description"),
]
# noms distinctifs quand la base donne le même nom de règne à deux souverains
DISPLAY = {"charles3": "Charles III le Simple", "charles-gros": "Charles III le Gros", "louis4": "Louis IV d'Outremer",
           "louis-enfant": "Louis IV l'Enfant", "louis2": "Louis II le Bègue", "louis2-it": "Louis II d'Italie",
           "louis3": "Louis III (fils de Louis le Bègue)", "louis-jeune": "Louis III le Jeune",
           "charles-prov": "Charles de Provence (charles-prov)", "charles-provence": "Charles de Provence (charles-provence)"}
LABEL = {"sceaux_souverain": "Types de sceaux (Douët d'Arcq)", "legende_litterature": "Légende : lectures publiées",
         "monogramme_litterature": "Monogramme : études", "chancellerie": "Chancellerie (recognitions)",
         ("temoins_souverain", "sceau"): "Originaux Karolin à sceau conservé",
         ("temoins_souverain", "monogramme"): "Documents Karolin à monogramme",
         ("temoins_souverain", "meilleur"): "Document de référence pour le sceau (site Karolin)"}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("’", "'")
    return re.sub(r"\s+", " ", s).strip()


ROMAN = {1: "i", 2: "ii", 3: "iii", 4: "iv", 5: "v", 6: "vi", 7: "vii", 8: "viii", 9: "ix", 10: "x", 11: "xi"}


def normalize(q: str) -> str:
    """Repli, et ordinaux ramenés à la forme des noms de la base : « 1er », « premier » → « ier », « Charles 3 » → « charles iii »."""
    s = fold(q)
    s = re.sub(r"\b(1er|1re|premier|premiere|1)\b", "ier", s)
    s = re.sub(r"\b([a-z]+) (\d{1,2})\b", lambda m: f"{m[1]} {ROMAN.get(int(m[2]), m[2])}" if m[1] not in ("n", "no") else m[0], s)
    return s


def _con():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


@lru_cache(maxsize=1)
def _sovereigns() -> dict:
    with _con() as con:
        return {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}


def _spans(pattern: str, text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"(?<![\w])" + re.escape(pattern) + r"(?![\w])", text)]


def sovereigns_in(question: str) -> list[str]:
    """Souverains nommés dans la question ; nom partagé sans épithète → tous les porteurs de ce nom."""
    q = normalize(question)
    found = []                                                     # (début, fin, {ids})
    for sid, alias in ALIASES:
        for sp in _spans(fold(alias), q):
            found.append((sp[0], sp[1], {sid}))
    names = {}
    for sid, name in _sovereigns().items():
        if sid == "merov-x":
            continue
        names.setdefault(normalize(name), set()).add(sid)
    for key, ids in names.items():
        for sp in _spans(key, q):
            found.append((sp[0], sp[1], set(ids)))
    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    keep = []
    for f in found:                                               # une mention contenue dans une plus longue est écartée
        if any(k[0] <= f[0] and f[1] <= k[1] and (k[1] - k[0]) > (f[1] - f[0]) for k in found):
            continue
        if any(k[0] == f[0] and k[1] == f[1] for k in keep):
            keep = [k if not (k[0] == f[0] and k[1] == f[1]) else (k[0], k[1], k[2] | f[2]) for k in keep]
            continue
        keep.append(f)
    out = []
    for _, _, ids in sorted(keep):
        for sid in sorted(ids):
            if sid not in out:
                out.append(sid)
    return out


def witnesses_in(question: str) -> list[str]:
    toks = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]{3,}", question))
    toks = {t.rstrip(".") for t in toks if re.search(r"\d", t) and "-" in t}
    if not toks:
        return []
    with _con() as con:
        return [r[0] for t in sorted(toks) for r in con.execute("SELECT id FROM witness WHERE id=? OR id=?", (t, t.upper()))]


def seal_types_in(question: str) -> list[dict]:
    q = normalize(question)
    nums = re.findall(r"\bn(?:°|o|º|um(?:ero)?)?\.? ?(\d{1,4})\b", q)
    if not nums or not re.search(r"douet|sceau", q):
        return []
    with _con() as con:
        return [dict(r) for n in nums for r in con.execute("SELECT * FROM seal_type WHERE num=?", (int(n),))]


def _first(rules, q: str) -> str | None:
    for pat, field in rules:
        if re.search(pat, q):
            return field
    return None


def _item(kind: str, prompt_q: str, fact: dict, label: str) -> dict:
    return {"kind": kind, "prompt": prompt_cb(prompt_q), "fact": fact, "question_canonique": prompt_q, "label": label}


def understand(question: str) -> list[dict]:
    """Questions de la forme d'entraînement correspondant à la question libre (vide si rien n'est compris)."""
    q = normalize(question)
    items = []
    for t in seal_types_in(question):
        field = _first(SEAL_FIELDS, q)
        fields = [field] if field else [f for f in T_SEAL if (t.get(f) or "").strip()]
        for f in fields:
            pq = T_SEAL[f]["eval"][0].format(num=t["num"], person=t["person"])
            items.append(_item("sceau_type", pq, {"id": t["id"], "field": f}, f"Douët d'Arcq n° {t['num']} — {f}"))
    for wid in witnesses_in(question):
        field = _first(WITNESS_FIELDS, q)
        fields = [field] if field else list(T_WIT)
        for f in fields:
            pq = T_WIT[f]["eval"][0].format(id=wid)
            items.append(_item("temoin_par_coeur", pq, {"id": wid, "field": f}, f"Notice {wid} — {f}"))
    if items:
        return items
    sids = sovereigns_in(question)
    seal = bool(re.search(r"\bsceau|sigill", q))
    legend = "legende" in q
    mono = "monogramme" in q
    chanc = bool(re.search(r"chancel|notaire|recogn", q))
    douet = bool(re.search(r"douet|inventaire|types? de sceau", q))
    lit = bool(re.search(r"etude|litterature|publi|page|reference|biblio|evoque|parle|source", q))
    docs = bool(re.search(r"document|acte|temoin|original|originaux|notice|karolin|gardent|conserv|subsiste", q))
    best = bool(re.search(r"meilleur|reference pour le sceau|illustr|sert de reference", q))
    for sid in sids:
        name = _sovereigns()[sid]
        tag = f" — {DISPLAY.get(sid, name)}"
        want = []
        if seal and best:
            want.append(("meilleur",))
        elif douet and (seal or legend):
            want.append(("sceaux_souverain",))
        elif legend:
            want.append(("legende_litterature",))
        elif seal and docs and not lit:
            want.append(("temoins_souverain", "sceau"))
        if mono:
            want += [("monogramme_litterature",)] if lit and not docs else \
                    [("temoins_souverain", "monogramme")] if docs and not lit else \
                    [("monogramme_litterature",), ("temoins_souverain", "monogramme")]
        if chanc:
            want.append(("chancellerie",))
        analyse = bool(re.search(r"pourquoi|en quoi|que nous apprenn?ent?|distingu|signification|iconograph|represent|"
                                 r"legitim|analys|compar|effigie|type|mode d'apposition", q))
        if analyse and (seal or legend):                            # question d'analyse : tout le dossier sigillaire
            want = [w for w in want if w[0] not in ("sceaux_souverain", "legende_litterature", "meilleur")
                    and w != ("temoins_souverain", "sceau")]
            want = [("sceaux_souverain",), ("legende_litterature",), ("temoins_souverain", "sceau"), ("meilleur",)] + want
        if not want and seal:                                       # « le sceau de Raoul » : tout le dossier sigillaire
            want = [("sceaux_souverain",), ("legende_litterature",), ("temoins_souverain", "sceau"), ("meilleur",)]
        if not want:                                                # le souverain seul : tout ce que la mémoire exacte sait
            want = [("sceaux_souverain",), ("legende_litterature",), ("temoins_souverain", "sceau"), ("meilleur",),
                    ("monogramme_litterature",), ("temoins_souverain", "monogramme"), ("chancellerie",)]
        for w in want:
            if w[0] == "meilleur":
                items.append(_item("temoins_souverain", T_SOV_WIT["meilleur"]["eval"][0].format(name=name),
                                   {"id": sid, "field": "best_seal_witness"}, LABEL[("temoins_souverain", "meilleur")] + tag))
            elif w[0] == "temoins_souverain":
                items.append(_item("temoins_souverain", T_SOV_WIT[w[1]]["eval"][0].format(name=name),
                                   {"sovereign_id": sid, "aspect": w[1]}, LABEL[w] + tag))
            else:
                tpl = {"sceaux_souverain": T_SOV_SEALS, "legende_litterature": T_LIT_LEG,
                       "monogramme_litterature": T_LIT_MONO, "chancellerie": T_CHANC}[w[0]]
                fact = {"sovereign_id": sid, **({"min_acts": 2} if w[0] == "chancellerie" else {})}
                items.append(_item(w[0], tpl["eval"][0].format(name=name), fact, LABEL[w[0]] + tag))
    return items


ABSENT = {"legende_litterature": "la littérature lue par KAROLIN ne rapporte aucune lecture de la légende du sceau de {name}",
          "monogramme_litterature": "la littérature lue par KAROLIN ne contient aucune mention relevée du monogramme de {name}",
          "temoins_souverain": "le site Karolin ne désigne pas de document de référence pour le sceau de {name}"}


def all_seal_types(sid: str) -> str | None:
    """Tous les types de Douët d'Arcq du souverain, sans coupure, chacun avec sa référence."""
    from karolin.training.sft_v3 import seal_ref
    with _con() as con:
        ts = [dict(r) for r in con.execute("SELECT * FROM seal_type WHERE sovereign_id=? ORDER BY CAST(num AS INTEGER)", (sid,))]
    if not ts:
        return None
    parts = []
    for t in ts:
        leg = (t["legend"] or "").strip()
        leg = f"« {leg} »" if leg and not leg.startswith("(") else (leg or "légende non donnée")
        extra = "; ".join(x for x in [(t["type"] or "").strip(), (t["form_dim"] or "").strip()] if x)
        parts.append(f"n° {t['num']} ({t['person']}, {t['years']}) : {leg}" + (f" — {extra}" if extra else "")
                     + f" ({seal_ref(t)})")
    return f"{len(ts)} type{'s' if len(ts) > 1 else ''} chez Douët d'Arcq — " + " ; ".join(parts) + "."


def resolve(item: dict, model_raw: str | None = None) -> dict:
    """Réponse vérifiée pour une question comprise : modèle si la barrière le vérifie, sinon mémoire exacte, sinon abstention."""
    from karolin.inference.exact_memory import system_answer
    from karolin.inference.fact_gate import gate_item
    out = system_answer(item, model_raw)
    if out["par"] == "abstention_barriere" and item["kind"] in ABSENT:
        sid = item["fact"].get("sovereign_id") or item["fact"].get("id")
        out = {"answer": DONT_KNOW.format(reason=ABSENT[item["kind"]].format(name=_sovereigns().get(sid, sid))),
               "par": "memoire_exacte", "signalements": []}
    if out["par"] == "memoire_exacte" and item["kind"] == "sceaux_souverain":
        full = all_seal_types(item["fact"]["sovereign_id"])          # la forme d'entraînement coupe à 250 caractères
        if full:
            out = {**out, "answer": full}
    res = {"label": item["label"], "question_canonique": item["question_canonique"], "reponse": out["answer"],
           "par": out["par"], "signalements": out.get("signalements", [])}
    if model_raw is not None:
        g = gate_item(item, model_raw)
        res["modele_brut"] = model_raw
        res["barriere"] = {"decision": g["decision"], "raison": g.get("reason", ""), "porteuses": g.get("porteuses", [])}
    return res


def answer(question: str, ask_model=None) -> dict:
    """`ask_model(prompt) -> str` : appel au modèle (facultatif)."""
    items = understand(question)
    if not items:
        raw = ask_model(prompt_cb(question.strip())) if ask_model else None
        return {"question": question, "comprise": False, "reponses": [],
                "modele_non_verifie": raw,
                "message": "Question non reconnue : nommer un souverain (ex. « Raoul », « Charles III le Simple »), une cote de "
                           "témoin Karolin ou un n° de Douët d'Arcq, et ce qui est demandé (sceaux, légende, monogramme, "
                           "chancellerie, date, lieu…). Rien de vérifiable n'en sort."}
    return {"question": question, "comprise": True,
            "reponses": [resolve(it, ask_model(it["prompt"]) if ask_model else None) for it in items]}


def show(res: dict) -> str:
    lines = []
    if not res["comprise"]:
        lines.append(res["message"])
        if res.get("modele_non_verifie"):
            lines.append(f"Sortie brute du modèle (NON VÉRIFIÉE, ne pas citer) : {res['modele_non_verifie']}")
        return "\n".join(lines)
    for r in res["reponses"]:
        src = {"modele_verifie": "modèle, vérifié par la barrière", "memoire_exacte": "mémoire exacte KAROLIN",
               "modele_abstention": "modèle (abstention)", "abstention_barriere": "abstention"}.get(r["par"], r["par"])
        lines.append(f"■ {r['label']}\n  RÉPONSE VÉRIFIÉE ({src}) : {r['reponse']}")
        if r["signalements"]:
            lines.append(f"  détails accessoires signalés : {r['signalements']}")
        if "modele_brut" in r:
            b = r["barriere"]
            lines.append(f"  modèle brut : {r['modele_brut']}")
            lines.append(f"  barrière : {b['decision']}" + (f" — {b['raison']}" if b["raison"] else ""))
    return "\n".join(lines)


def main(argv=None) -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = answer(" ".join(a.question))
    print(json.dumps(res, ensure_ascii=False, indent=1) if a.json else show(res))


if __name__ == "__main__":
    main()
