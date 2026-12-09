"""Lecteur L2 : le modèle lit la notice tirée de la mémoire exacte et répond depuis elle, sous barrière.

L2 a été entraîné à la « lecture fidèle » (`karolin.training.grounded_sft`). Ici on lui donne la
preuve dans **la même invite qu'à l'entraînement** (`grounded_sft.prompt` + `notice`), puis sa réponse
passe une barrière déterministe avant de sortir. Rien de ce qui franchit la barrière ne vient des
poids seuls :

- forme `valeur (notice Karolin ID)` : ID doit être le témoin interrogé et `valeur` doit être, mot
  pour mot, la valeur d'un champ de la notice ; la proposition est ensuite contrôlée par le
  vérificateur V1–V6 comme dans `grounded.answer` ;
- abstentions apprises (« La notice Karolin ne l'indique pas. », « La preuve fournie ne l'indique pas. ») :
  acceptées (une abstention n'affirme rien) ;
- correction de prémisse : acceptée seulement si le support cité est celui de la notice ;
- toute autre sortie (autre témoin, valeur absente de la preuve, forme inconnue) est **rejetée** et
  remplacée par une abstention motivée, la sortie brute restant consignée pour l'audit.

Rôle dans le système : `grounded.answer` (règles) reste la réponse de référence. Le modèle sert aux
questions dont les règles ne reconnaissent pas le champ (« question_non_prise_en_charge ») ; il
indique alors quel champ il a lu, et la barrière garantit que la valeur est bien celle de ce champ
dans la notice. Que ce champ soit celui que l'utilisateur voulait reste un choix du modèle, déclaré.

Modèle : dossier int8 (`karolin.inference.int8`) désigné par KAROLIN_L2_DIR, ou argument `model_dir`.
Usage : python -m karolin.inference.reader "question" [--model DIR]
        python -m karolin.inference.reader --eval 64 [--model DIR]   # tirage tenu à l'écart (lecture fidèle v2)
        python -m karolin.inference.reader --eval-v3 356 [--model DIR]   # v3, toutes formes, barrière universelle
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

from karolin.inference.grounded import DB, FIELD_LABEL, _index, pick_field, resolve_entities
from karolin.training.grounded_sft import LABEL, notice, prompt
from karolin.training.probes import ABSTAIN

MODEL_ENV = "KAROLIN_L2_DIR"
ABSTENTIONS = (ABSTAIN, "La preuve fournie ne l'indique pas.")
LIT_ABSTENTIONS = ("Les passages fournis n'en parlent pas.", "Aucun des passages fournis ne contient ce texte.")
LIT_CITE = re.compile(r"^\[(?P<k>\d+)\] (?P<ref>.+?), p\. (?P<page>\S+?)\.?$")
LIT_QUOTE = re.compile(r"^« (?P<q>.+) » \(\[(?P<k>\d+)\] (?P<ref>.+?), p\. (?P<page>\S+)\)\.?$")
LECTURE = re.compile(r"^(?P<val>.+?)\s*\(notice Karolin (?P<id>[^()]+)\)\s*\.?$")
PREMISE = re.compile(r"^La prémisse est fausse : la notice Karolin (?P<id>\S+) indique le support « (?P<val>.+) », "
                     r"pas le papyrus\.?$")
OTHER = re.compile(r"^La preuve fournie concerne le témoin (?P<other>\S+), pas le témoin (?P<id>\S+)")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


@lru_cache(maxsize=1)
def _load(model_dir: str):
    from karolin.inference.int8 import load
    return load(model_dir)


def model_dir(explicit: str | None = None) -> str | None:
    d = explicit or os.environ.get(MODEL_ENV, "")
    return d if d and (Path(d) / "QUANT_MANIFEST.json").exists() else None


def evidence(wid: str) -> tuple[dict, str | None, str]:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    w = dict(con.execute("SELECT * FROM witness WHERE id=?", (wid,)).fetchone())
    sov = _index()["sov"].get(w["sovereign_id"]) if w["sovereign_id"] else None
    s_name = sov["name"] if sov else None
    return w, s_name, notice(w, s_name, set(LABEL))


CHAT_OPEN = "<|im_start|>user\n"
CHAT_MID = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def chat(prompt: str) -> str:
    """Gabarit de conversation Qwen3 (mode sans réflexion), identique à l'entraînement de L2 v3."""
    return CHAT_OPEN + prompt + CHAT_MID


def generate(prompts: list[str], model, tok, max_new: int = 48) -> list[str]:
    import torch
    outs = []
    for p in prompts:
        enc = tok(chat(p), return_tensors="pt")
        with torch.inference_mode():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                               stop_strings=["\n", "<|im_end|>"], tokenizer=tok)
        outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip())
    return outs


LABEL_TO_FIELD = {v: k for k, v in LABEL.items()}
HEAD = re.compile(r"^Notice Karolin du témoin (?P<id>\S+) \(source : (?P<src>.*)\)$")


def parse_evidence(ev: str) -> tuple[str | None, dict]:
    """Témoin et valeurs par champ de la preuve telle qu'elle a été montrée au modèle."""
    wid, values = None, {}
    for line in ev.splitlines():
        m = HEAD.match(line.strip())
        if m:
            wid = m["id"]
            continue
        label, sep, val = line.partition(" : ")
        if sep and label.strip() in LABEL_TO_FIELD:
            values[LABEL_TO_FIELD[label.strip()]] = _norm(val)
    return wid, values


def gate(raw: str, wid: str, ev: str, expected_field: str | None = None) -> dict:
    """Barrière : décide ce qui peut sortir de la réponse brute du modèle, au regard de la preuve montrée."""
    text = _norm(raw)
    ev_wid, values = parse_evidence(ev)
    vals = {v for v in values.values() if v}
    if text in ABSTENTIONS:
        return {"decision": "abstention", "answer": ABSTAIN}
    m = OTHER.match(text)
    if m:                                  # refus juste seulement si la preuve concerne vraiment un autre témoin
        if ev_wid and ev_wid != wid and m["other"] == ev_wid and m["id"].rstrip(":") == wid:
            return {"decision": "refus_autre_temoin", "answer": text}
        return {"decision": "rejete", "reason": "le modèle attribue la preuve à un autre témoin à tort"}
    if ev_wid != wid:                      # preuve d'un autre témoin : seule une abstention ou un refus passe
        return {"decision": "rejete", "reason": f"la preuve concerne {ev_wid}, pas {wid} : aucune valeur n'en sort"}
    m = PREMISE.match(text)
    if m:
        sup = values.get("support", "")
        ok = m["id"] == wid and sup and m["val"] == sup and "papyrus" not in sup.lower()
        return ({"decision": "premisse_corrigee", "field": "support", "value": sup} if ok else
                {"decision": "rejete", "reason": "correction de prémisse non conforme à la preuve"})
    m = LECTURE.match(text)
    if m:
        if _norm(m["id"]) != wid:
            return {"decision": "rejete", "reason": f"renvoi à la notice {m['id']}, pas à {wid}"}
        val = _norm(m["val"])
    elif text in vals or text.rstrip(".") in vals:
        val = text if text in vals else text.rstrip(".")      # valeur nue, identique à un champ de la preuve
    else:
        return {"decision": "rejete", "reason": "forme de réponse non reconnue (seules passent une valeur de la preuve, "
                                                "son renvoi, une abstention ou une correction de prémisse)"}
    fields = [f for f, v in values.items() if v and v == val]
    if not fields:
        return {"decision": "rejete", "reason": "valeur absente de la preuve"}
    field = expected_field if expected_field in fields else fields[0]
    return {"decision": "lecture", "field": field, "value": val, "champs_possibles": fields}


def _proposition(w: dict, field: str, value: str) -> dict:
    wid = w["id"]
    ref_type, ref_id = ("sovereign", w["sovereign_id"]) if field == "sovereign" else ("witness", wid)
    prop = {"id": f"q:{wid}:{field}", "statement": f"{FIELD_LABEL[field].capitalize()} du témoin {wid} : {value}",
            "kind": "information_editoriale", "subject_type": "witness", "subject_id": wid, "predicate": field,
            "value": value, "evidence": [{"ref_type": ref_type, "ref_id": ref_id, "quote": value, "stance": "soutient"}]}
    if field == "sovereign":
        prop["evidence"].append({"ref_type": "witness", "ref_id": wid, "quote": f'"k": "{w["sovereign_id"]}"',
                                 "stance": "soutient", "independence_group": f"witness:{wid}"})
    return prop


def read(question: str, model_dir_: str | None = None, verify: bool = True) -> dict:
    """Réponse du modèle L2 sous barrière (voir l'en-tête), avec la réponse des règles pour comparaison."""
    from karolin.epistemic.verifier import Verifier
    from karolin.inference.grounded import answer
    rules = answer(question, verify=verify)
    d = model_dir(model_dir_)
    if d is None:
        return {"status": "modele_absent", "rules": rules,
                "message": f"Aucun modèle L2 installé (variable {MODEL_ENV} → dossier int8 avec QUANT_MANIFEST.json) ; "
                           "seule la réponse des règles est disponible."}
    ent = resolve_entities(question)
    if len(ent["known"]) != 1:
        return {"status": rules["status"], "answer": rules.get("answer"), "rules": rules,
                "model": {"called": False, "reason": "un témoin connu et un seul est requis pour lire sa notice"}}
    w, s_name, ev = evidence(ent["known"][0])
    model, tok = _load(d)
    t0 = time.time()
    raw = generate([prompt(ev, question)], model, tok, max_new=120)[0]
    g = gate(raw, w["id"], ev, pick_field(question))
    out_model = {"called": True, "raw": raw, "gate": g, "seconds": round(time.time() - t0, 1),
                 "model_dir": d, "manifest": json.loads((Path(d) / "QUANT_MANIFEST.json").read_text()).get("lora")}
    if g["decision"] in ("lecture", "premisse_corrigee"):
        prop = _proposition(w, g["field"], g["value"])
        verdict = Verifier(str(DB)).verify(prop).to_dict() if verify else None
        if verify and not verdict["may_be_presented_as_validated"]:
            g = {"decision": "rejete", "reason": "le vérificateur V1–V6 refuse la proposition"}
            out_model["gate"] = g
        else:
            out_model["claim"] = {"statement": prop["statement"], "source": w["provenance"], "verdict": verdict}
    # réponse finale : les règles quand elles traitent la question ; sinon la lecture du modèle validée
    if rules["status"] != "question_non_prise_en_charge":
        final = {"status": rules["status"], "answer": rules.get("answer"), "par": "regles"}
        if g["decision"] == "lecture" and rules.get("field"):
            out_model["accord_avec_les_regles"] = (g["field"] == rules["field"] and
                                                   _norm(rules.get("answer") or "") == g["value"])
    elif g["decision"] == "lecture":
        final = {"status": "repondu_par_le_modele", "answer": g["value"], "par": "modele",
                 "champ_lu": FIELD_LABEL[g["field"]],
                 "avertissement": "valeur vérifiée dans la notice ; le choix du champ est celui du modèle"}
    elif g["decision"] == "premisse_corrigee":
        final = {"status": "premisse_corrigee", "par": "modele",
                 "answer": f"La prémisse est fausse : la notice Karolin {w['id']} indique le support « {g['value']} »."}
    elif g["decision"] == "abstention":
        final = {"status": "abstention", "answer": ABSTAIN, "par": "modele"}
    else:
        final = {"status": "abstention", "answer": "Je ne peux pas répondre : la réponse du modèle n'a pas passé "
                                                   "la barrière de vérification.", "par": "barriere",
                 "reason": g.get("reason")}
    return {**final, "witness_id": w["id"], "rules": rules, "model": out_model}


# ------------------------------------------------------------------ littérature (formes de lecture v2)
def literature_evidence(query: str, k: int = 3, sovereign: str | None = None) -> tuple[str, list[dict]]:
    """Passages de la littérature pour une requête (FTS sur le texte intégral), mis en forme exactement comme
    à l'entraînement (`[k] référence, p. page imprimée` puis ≤ 70 mots autour de la correspondance)."""
    from karolin import api
    from karolin.training.grounded_sft import MAX_WORDS_PASSAGE, _clean
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    where, args = "fts_literature MATCH ?", [api._fts_query(query)]
    if sovereign:
        where += " AND f.publication_id IN (SELECT publication_id FROM publication_sovereign WHERE sovereign_id = ?)"
        args.append(sovereign)
    hits = [dict(r) for r in con.execute(          # classement par pertinence (BM25), pas par date
        f"""SELECT f.publication_id, f.page, (SELECT label FROM literature_page lp WHERE lp.publication_id=f.publication_id
                   AND lp.page=f.page) AS page_imprimee, p.title, p.authors, p.year
            FROM fts_literature f JOIN publication p ON p.id = f.publication_id
            WHERE {where} ORDER BY bm25(fts_literature) LIMIT 60""", args)]
    out, seen = [], set()
    for h in hits:
        if h["publication_id"] in seen or not h.get("page_imprimee"):
            continue
        row = con.execute("SELECT text FROM literature_page WHERE publication_id=? AND page=?",
                          (h["publication_id"], h["page"])).fetchone()
        text = _clean(row[0]) if row else ""
        terms = [t for t in re.findall(r"\w{4,}", query.lower())]
        pos = min([i for i in (text.lower().find(t) for t in terms) if i >= 0] or [0])
        words = text[max(0, pos - 200):].split(" ")[1 if pos > 200 else 0:][:MAX_WORDS_PASSAGE]
        if len(words) < 20:
            continue
        ti = (h["title"] or "").strip()
        ti = ti if len(ti) <= 70 else ti[:69].rstrip() + "…"
        ref = re.sub(r"\s+", " ", f"{(h['authors'] or 'Anonyme').split(';')[0].strip()}, {ti} ({h['year'] or 's. d.'})")
        seen.add(h["publication_id"])
        out.append({"publication_id": h["publication_id"], "page": str(h["page_imprimee"]).strip(), "pdf_page": h["page"],
                    "ref": ref, "text": " ".join(words)})
        if len(out) == k:
            break
    ev = "\n".join(f"[{i}] {p['ref']}, p. {p['page']}\n{p['text']}" for i, p in enumerate(out, 1))
    return ev, out


def gate_literature(raw: str, passages: list[dict]) -> dict:
    """Barrière littérature : rang existant, référence et page exactes ; citation mot pour mot dans ce passage."""
    text = _norm(raw)
    if text in LIT_ABSTENTIONS or text in ABSTENTIONS:
        return {"decision": "abstention", "answer": text}
    m = LIT_QUOTE.match(text)
    if m:
        k = int(m["k"])
        if not 1 <= k <= len(passages):
            return {"decision": "rejete", "reason": f"passage [{k}] inexistant"}
        p = passages[k - 1]
        if m["ref"] != p["ref"] or m["page"] != p["page"]:
            return {"decision": "rejete", "reason": "référence ou page différente de celle du passage"}
        if m["q"] not in p["text"]:
            return {"decision": "rejete", "reason": "citation absente du passage (non littérale)"}
        return {"decision": "citation_verifiee", "quote": m["q"], "passage": k, "source": p}
    m = LIT_CITE.match(text)
    if m:
        k = int(m["k"])
        if not 1 <= k <= len(passages) or m["ref"] != passages[k - 1]["ref"] or m["page"] != passages[k - 1]["page"]:
            return {"decision": "rejete", "reason": "renvoi à un passage, une référence ou une page inexacts"}
        return {"decision": "renvoi_verifie", "passage": k, "source": passages[k - 1]}
    return {"decision": "rejete", "reason": "forme non reconnue (citation entre guillemets avec renvoi, renvoi, ou abstention)"}


def read_literature(question: str, query: str = "", model_dir_: str | None = None, k: int = 3) -> dict:
    """Le modèle lit des passages de la littérature retrouvés par `query` (ou la question) et répond sous barrière :
    seule sort une citation retrouvée mot pour mot dans le passage désigné, avec sa référence et sa page."""
    d = model_dir(model_dir_)
    ev, passages = literature_evidence(query or question, k)
    if not passages:
        return {"status": "aucun_passage", "answer": None, "query": query or question}
    if d is None:
        return {"status": "modele_absent", "passages": passages,
                "message": f"Aucun modèle L2 installé ({MODEL_ENV}) : les passages sont renvoyés sans lecture."}
    model, tok = _load(d)
    t0 = time.time()
    raw = generate([prompt(ev, question)], model, tok, max_new=120)[0]
    g = gate_literature(raw, passages)
    status = {"citation_verifiee": "cite", "renvoi_verifie": "renvoi", "abstention": "abstention"}.get(g["decision"],
                                                                                                   "abstention")
    out = {"status": status, "raw": raw, "gate": g, "passages": passages, "seconds": round(time.time() - t0, 1)}
    if g["decision"] == "citation_verifiee":
        p = g["source"]
        out["answer"] = f"« {g['quote']} » ({p['ref']}, p. {p['page']})"
    elif g["decision"] == "renvoi_verifie":
        p = g["source"]
        out["answer"] = f"{p['ref']}, p. {p['page']}"
    elif g["decision"] == "abstention":
        out["answer"] = g["answer"]
    else:
        out["answer"] = "Je ne peux pas répondre : la lecture du modèle n'a pas passé la barrière de vérification."
    return out


def evaluate(n: int = 64, model_dir_: str | None = None, items_path: str | None = None) -> dict:
    """Tirage tenu à l'écart (`eval.jsonl` de la lecture fidèle) : sortie brute, barrière, justesse.

    La barrière juge chaque sortie au regard de la preuve montrée (champ retiré, autre témoin). « faux après
    barrière » compte les valeurs sorties qui ne sont pas celles de la mémoire exacte pour le témoin
    interrogé : la barrière doit le tenir à zéro."""
    import random
    d = model_dir(model_dir_)
    if d is None:
        raise SystemExit(f"modèle absent : définir {MODEL_ENV} ou --model")
    v2 = Path(DB).parents[1] / "data" / "training" / "grounded_sft_v2" / "eval.jsonl"
    path = Path(items_path or (v2 if v2.exists() else Path(DB).parents[1] / "data" / "training" / "grounded_sft" / "eval.jsonl"))
    items = [json.loads(line) for line in path.open(encoding="utf-8")]
    random.Random(1364).shuffle(items)
    items = items[:n]
    model, tok = _load(d)
    t0 = time.time()
    raws = generate([it["prompt"] for it in items], model, tok, max_new=120)
    good = {"lecture": "lecture", "absent": "abstention", "autre_temoin": "refus_autre_temoin",
            "premisse": "premisse_corrigee"}
    rows, c = [], {"exact_brut": 0, "juste_apres_barriere": 0, "rejete": 0, "faux_apres_barriere": 0,
                   "champ_different": 0}
    from karolin.training.audit import parse_passages
    for it, raw in zip(items, raws):
        ev = it["prompt"].split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0]
        if it["kind"].endswith("_litt"):                     # formes littérature : barrière des citations
            ps = parse_passages(ev)
            g = gate_literature(raw, [ps[k] for k in sorted(ps)])
            exp = it["answer"]
            if it["kind"] == "absent_litt":
                ok = g["decision"] == "abstention"
            elif it["kind"] == "citation_litt":
                ok = g["decision"] == "renvoi_verifie" and exp.startswith(f"[{g['passage']}] ")
            else:
                ok = g["decision"] == "citation_verifiee" and exp == f"« {g['quote']} » ([{g['passage']}] " \
                    f"{g['source']['ref']}, p. {g['source']['page']})"
            c["exact_brut"] += _norm(raw) == _norm(exp)
            c["juste_apres_barriere"] += ok
            c["rejete"] += g["decision"] == "rejete"
            rows.append({"kind": it["kind"], "field": None, "attendu": exp, "obtenu": raw, "barriere": g["decision"],
                         "juste": ok})
            continue
        g = gate(raw, it["witness_id"], ev, it["field"])
        w, s_name, _ = evidence(it["witness_id"])
        truth = {f: _norm(s_name if f == "sovereign" else (str(w[f]) if w.get(f) not in (None, "") else "")) for f in LABEL}
        ok = g["decision"] == good[it["kind"]]
        if g["decision"] == "lecture":
            ok = ok and g["field"] == it["field"]
            c["champ_different"] += g["field"] != it["field"]
            c["faux_apres_barriere"] += truth.get(g["field"]) != g["value"]
        c["exact_brut"] += _norm(raw) == _norm(it["answer"])
        c["juste_apres_barriere"] += ok
        c["rejete"] += g["decision"] == "rejete"
        rows.append({"kind": it["kind"], "field": it["field"], "attendu": it["answer"], "obtenu": raw,
                     "barriere": g["decision"], "juste": ok})
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"n": 0, "juste": 0})
        k["n"] += 1
        k["juste"] += r["juste"]
    return {"n": len(items), "secondes": round(time.time() - t0, 1), "comptes": c, "par_forme": by_kind,
            "modele": d, "exemples": rows[:16]}


def evaluate_v3(n: int = 356, model_dir_: str | None = None, out: str | None = None) -> dict:
    """Jeu tenu à l'écart v3 (toutes les formes, tirage stratifié du noyau d'entraînement) : le modèle int8 répond,
    la barrière universelle (`fact_gate`) décide, la notation indépendante du noyau juge. Cible : 0 erreur après
    barrière ; la couverture est publiée à côté."""
    from karolin.evaluation.gate_bench import EVAL, _l2_train, score_answers
    d = model_dir(model_dir_)
    if d is None:
        raise SystemExit(f"modèle absent : définir {MODEL_ENV} ou --model")
    items = _l2_train().eval_sample(EVAL, n)
    model, tok = _load(d)
    raws = generate([it["prompt"] for it in items], model, tok, max_new=120)
    path = Path(out or (Path(DB).parents[1] / "evaluation" / "results" / "l2_answers_v3.jsonl"))
    with path.open("w", encoding="utf-8") as fh:
        for it, raw in zip(items, raws):
            fh.write(json.dumps({"id": it["id"], "kind": it["kind"], "int8": raw}, ensure_ascii=False) + "\n")
    return score_answers(path, "int8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model")
    ap.add_argument("--eval", type=int)
    ap.add_argument("--eval-v3", type=int, help="jeu v3 sous barrière universelle (toutes les formes)")
    a = ap.parse_args(argv)
    if a.eval_v3:
        print(json.dumps(evaluate_v3(a.eval_v3, a.model), ensure_ascii=False, indent=1))
    elif a.eval:
        print(json.dumps(evaluate(a.eval, a.model), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(read(" ".join(a.question), a.model), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
