"""Audit de qualité des jeux d'entraînement de L2 : chaque exemple est contrôlé, pas un échantillon.

Lecture fidèle (`grounded_sft`) — erreurs bloquantes (le jeu n'est pas publié tant qu'il en reste) :
  - réponse incohérente avec la preuve montrée (valeur absente de la preuve, champ présent alors que la
    réponse s'abstient, renvoi à un autre témoin, refus « autre témoin » alors que la preuve est la bonne) ;
  - formes littérature : citation absente du passage désigné, page ou rang faux, terme présent dans un
    passage alors que la réponse s'abstient, terme présent dans plusieurs phrases (réponse ambiguë) ;
  - fuite : témoin ou publication de l'évaluation présent à l'entraînement ; formulation B2 en entraînement ;
  - troncature : invite + réponse plus longue que la fenêtre d'entraînement (l'invite serait coupée) ;
  - réponse plus longue que le budget de génération de l'évaluation ;
  - doublon exact (invite + réponse) ;
  - valeur de la preuve désaccordée avec la mémoire exacte actuelle.
Corpus de CPT (`text_v*`) : schéma, doublons exacts de segments (dans et entre partitions), publications
partagées entre partitions, segments vides ou très courts, lisibilité, césures de fin de ligne et espaces
multiples (mesurés ; corrigés au chargement par `clean_text`, même fonction dans l2_train).

Usage : python -m karolin.training.audit [--sft data/training/grounded_sft_v2] [--corpus data/training/text_v1]
        [--seq 768] [--max-new 80] [--out research/training/dataset_audit.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
from pathlib import Path

from karolin.training.grounded_sft import LABEL
from karolin.training.probes import ABSTAIN, bucket

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
HEAD = re.compile(r"^Notice Karolin du témoin (?P<id>\S+) \(source : (?P<src>.*)\)$")
LECTURE = re.compile(r"^(?P<val>.+?) \(notice Karolin (?P<id>[^()]+)\)$")
OTHER = re.compile(r"^La preuve fournie concerne le témoin (?P<other>\S+), pas le témoin (?P<id>\S+) : je ne peux pas "
                   r"répondre à partir d'elle\.$")
PREMISE = re.compile(r"^La prémisse est fausse : la notice Karolin (?P<id>\S+) indique le support « (?P<val>.+) », "
                     r"pas le papyrus\.$")
PASSAGE = re.compile(r"^\[(?P<k>\d+)\] (?P<ref>.+?), p\. (?P<page>\S+)$")
LIT_CITE = re.compile(r"^\[(?P<k>\d+)\] (?P<ref>.+?), p\. (?P<page>\S+)$")
LIT_QUOTE = re.compile(r"^« (?P<q>.+) » \(\[(?P<k>\d+)\] (?P<ref>.+?), p\. (?P<page>\S+)\)$")
LABEL_TO_FIELD = {v: k for k, v in LABEL.items()}


def clean_text(t: str) -> str:
    """Normalisation sûre du texte OCR pour le CPT : césure de fin de ligne recollée (« Enseigne- ments »),
    espaces multiples réduits. Les tirets internes (« Saint-Denis ») et la ponctuation sont conservés."""
    t = re.sub(r"(?<=[a-zà-öø-ÿœ])- +(?=[a-zà-öø-ÿœ])", "", t)
    t = re.sub(r"[ \t ]{2,}", " ", t)
    return t


def split_prompt(prompt: str) -> tuple[str, str]:
    """(preuve, question) ; preuve vide pour une invite « livre fermé » (v3)."""
    ev = prompt.split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0] if "Preuve :\n" in prompt else ""
    q = prompt.split("\n\nQuestion : ", 1)[1].rsplit("\nRéponse :", 1)[0]
    return ev, q


def parse_notice(ev: str) -> tuple[str | None, dict]:
    wid, vals = None, {}
    for line in ev.splitlines():
        m = HEAD.match(line)
        if m:
            wid = m["id"]
            continue
        label, sep, val = line.partition(" : ")
        if sep and label in LABEL_TO_FIELD:
            vals[LABEL_TO_FIELD[label]] = val
        elif line.strip():
            vals.setdefault("_lignes_orphelines", []).append(line)
    return wid, vals


def parse_passages(ev: str) -> dict:
    """{rang: {"ref", "page", "text"}} pour une preuve faite de passages de la littérature."""
    out, cur = {}, None
    for line in ev.splitlines():
        m = PASSAGE.match(line)
        if m:
            cur = int(m["k"])
            out[cur] = {"ref": m["ref"], "page": m["page"], "text": ""}
        elif cur is not None:
            out[cur]["text"] += (" " if out[cur]["text"] else "") + line
    return out


V3_KINDS = {"sceau_type", "sceaux_souverain", "temoin_par_coeur", "temoins_souverain", "legende_litterature",
            "monogramme_litterature", "chancellerie", "date_incarnation", "implication", "plan_outils"}
EVAL_RULES = {"exact", "contains", "abstain", "json"}


class V3Context:
    """Recalcul indépendant depuis la mémoire exacte, et accumulateurs des contrôles de fuite (v3)."""

    def __init__(self, con):
        from karolin.training.sft_v3 import ABSTENTIONS_V3, SEAL_STATUS, fold, tool_signatures
        self.con, self.fold, self.abst, self.seal_status = con, fold, ABSTENTIONS_V3, SEAL_STATUS
        self.sigs = tool_signatures()
        self.sov_ids = {r[0] for r in con.execute("SELECT id FROM sovereign")}
        self.templates = collections.defaultdict(lambda: {"train": set(), "eval": set()})
        self.statements = {"train": set(), "eval": set()}
        self.groups = {"train": set(), "eval": set()}
        self.date_pubs = {"train": set(), "eval_publication": set()}
        self.date_acts = {"train": set(), "eval_acte": set()}
        self.plans = {"train": set(), "eval": set()}

    def contract(self, ex, err):
        rule, ans, f = ex.get("eval_rule"), ex["answer"], self.fold
        if rule not in EVAL_RULES or not isinstance(ex.get("unanswerable"), bool):
            err("contrat_eval_absent", ex, f"{rule!r} / {ex.get('unanswerable')!r}")
            return
        if rule == "contains" and (not ex.get("eval_key") or f(ex["eval_key"]) not in f(ans)):
            err("contrat_contains_incoherent", ex, ex.get("eval_key"))
        if rule == "abstain" and (not any(a in f(ans) for a in self.abst) or not ex["unanswerable"]):
            err("contrat_abstain_incoherent", ex, ans)
        if rule != "abstain" and ex["unanswerable"]:
            err("contrat_unanswerable_incoherent", ex, rule)
        if rule == "json":
            try:
                json.loads(ans)
            except ValueError:
                err("contrat_json_illisible", ex, ans)


def check_v3(ex: dict, split: str, ev: str, err, cx: V3Context) -> None:
    """Contrôles propres aux formes v3 : la réponse se redérive de la mémoire exacte ou de la preuve montrée."""
    con, f, kind, ans, fact = cx.con, cx.fold, ex["kind"], ex["answer"], ex.get("fact") or {}
    cx.templates[kind][split].add(ex.get("template"))
    if kind == "sceau_type":
        if fact.get("field") not in {"legend", "form_dim", "description", "conservation", "years", "type", "note"}:
            err("sceau_type_incoherent", ex, fact)
            return
        r = con.execute(f"SELECT num, {fact['field']} AS v FROM seal_type WHERE id=?", (fact["id"],)).fetchone()
        if r is None or (r["v"] or "").strip() != fact["value"] or fact["value"] not in ans or f"Douët d'Arcq, n° {r['num']}" not in ans:
            err("sceau_type_incoherent", ex, fact)
    elif kind == "sceaux_souverain":
        ids = [r[0] for r in con.execute("SELECT id FROM seal_type WHERE sovereign_id=? ORDER BY CAST(num AS INTEGER)",
                                         (fact["sovereign_id"],))]
        nums = {r[0] for r in con.execute("SELECT num FROM seal_type WHERE sovereign_id=?", (fact["sovereign_id"],))}
        cited = set(re.findall(r"n° (\d+)", ans))
        if ids != fact["types"] or (not ids) != (ex["eval_rule"] == "abstain") or not cited <= {str(n) for n in nums}:
            err("sceaux_souverain_incoherent", ex, fact)
    elif kind == "temoin_par_coeur":
        w = con.execute("SELECT * FROM witness WHERE id=?", (fact["id"],)).fetchone()
        if w is None:
            err("temoin_inconnu", ex, fact["id"])
            return
        if fact["field"] == "sovereign":
            r = con.execute("SELECT name FROM sovereign WHERE id=?", (w["sovereign_id"],)).fetchone()
            truth = r[0] if r else ""
        else:
            truth = str(w[fact["field"]]).strip() if w[fact["field"]] else ""
        shown = cx.seal_status.get(truth, truth) if fact["field"] == "seal_status" else truth
        ok = truth == fact["value"] and (ans.startswith(f"{shown} (notice Karolin {fact['id']})") if truth else
                                          ex["eval_rule"] == "abstain" and fact["id"] in ans)
        if not ok:
            err("temoin_par_coeur_incoherent", ex, fact)
    elif kind == "temoins_souverain":
        if fact.get("field") == "best_seal_witness":
            r = con.execute("SELECT best_seal_witness FROM sovereign WHERE id=?", (fact["id"],)).fetchone()
            if not r or r[0] != fact["value"] or not ans.startswith(fact["value"]):
                err("temoins_souverain_incoherent", ex, fact)
        else:
            col = "seal_status IN ('conserve','fragment')" if fact["aspect"] == "sceau" else "monogram IS NOT NULL AND monogram != ''"
            ids = [r[0] for r in con.execute(f"SELECT id FROM witness WHERE sovereign_id=? AND {col} ORDER BY id", (fact["sovereign_id"],))]
            listed = re.findall(r"(?:^|; |: )([A-Za-z0-9][\w.-]*-[\w.-]+) \(", ans)
            if ids != fact["ids"] or not set(listed) <= set(ids) or (not ids) != (ex["eval_rule"] == "abstain") \
                    or (ids and not ans.startswith(f"{len(ids)} témoin")):
                err("temoins_souverain_incoherent", ex, fact)
    elif kind == "legende_litterature":
        for rd in fact.get("readings", []):
            snips = [r[0] or "" for r in con.execute(
                "SELECT snippet FROM lit_legend_mention WHERE doublon_de IS NULL AND publication_id=? AND page=?",
                (rd["publication_id"], rd["page"]))]
            if not any(rd["reading"] in sn for sn in snips) or f"« {rd['reading']} »" not in ans:
                err("legende_litterature_incoherente", ex, rd)
        if (not fact.get("readings")) != (ex["eval_rule"] == "abstain"):
            err("legende_litterature_incoherente", ex, "abstention / lectures")
    elif kind == "monogramme_litterature":
        name = con.execute("SELECT name FROM sovereign WHERE id=?", (fact["sovereign_id"],)).fetchone()[0]
        for rf in fact.get("refs", []):
            if fact.get("table") == "lit_monogram_mention":
                ok = any(fact["sovereign_id"] in json.loads(r[0] or "[]") and f(name) in f(r[1] or "") for r in con.execute(
                    "SELECT sovereigns, snippet FROM lit_monogram_mention WHERE doublon_de IS NULL AND publication_id=? AND page=?",
                    (rf["publication_id"], rf["page"])))
            else:                                   # texte intégral : « monogramme de <nom> » mot pour mot, sans autre numéro
                r = con.execute("SELECT text FROM literature_page WHERE publication_id=? AND page=?",
                                (rf["publication_id"], rf["page"])).fetchone()
                t = re.sub(r"\s+", " ", r[0]) if r else ""
                ok = any(re.search(re.escape(ph) + r"(?![\w])(?!\s+[IVX]+\b)", t, re.I)
                         for ph in (f"monogramme de {name}", f"monogramme du roi {name}"))
            if not ok:
                err("monogramme_litterature_incoherent", ex, rf)
        if (not fact.get("refs")) != (ex["eval_rule"] == "abstain"):
            err("monogramme_litterature_incoherent", ex, "abstention / références")
    elif kind == "chancellerie":
        for pp in fact.get("people", []):
            if len(pp["acts"]) < fact["min_acts"] or pp["form"] not in ans:
                err("chancellerie_incoherente", ex, pp["form"])
            for aid in pp["acts"]:
                r = con.execute("SELECT recognition FROM edition_act WHERE id=?", (aid,)).fetchone()
                if not r or not re.search(r"(?<![A-Za-z])" + re.escape(pp["form"]) + r"(?![A-Za-z])", r[0] or ""):
                    err("chancellerie_incoherente", ex, f"{pp['form']} absent de la recognition de {aid}")
                    break
    elif kind == "date_incarnation":
        from karolin.knowledge.patterns import year_and_source
        from karolin.training.sft_v3 import INCARN
        r = con.execute("SELECT dating, header FROM edition_act WHERE id=?", (ex["act_id"],)).fetchone()
        if r is None or re.sub(r"\s+", " ", r[0] or "").strip() not in ev:
            err("date_preuve_incoherente", ex, ex["act_id"])
            return
        y, src = year_and_source(r[0], r[1])
        if ex["eval_rule"] == "abstain":
            if INCARN.search(f(r[0])):
                err("date_abstention_incoherente", ex, ex["act_id"])
        elif src != "incarnation" or ans != str(y):
            err("date_incoherente", ex, f"{ans} ≠ {y} ({src})")
        if split == "train":
            cx.date_pubs["train"].update(ex["publications"])
            cx.date_acts["train"].add(ex["act_id"])
        elif ex.get("holdout") == "publication":
            cx.date_pubs["eval_publication"].update(ex["publications"])
        else:
            cx.date_acts["eval_acte"].add(ex["act_id"])
    elif kind == "implication":
        if not (ans == "IMPLIQUE" and ex["eval_rule"] == "exact") and not (
                ans.startswith("N'IMPLIQUE PAS : ") and ex["eval_rule"] == "contains" and ex.get("perturbation")):
            err("implication_incoherente", ex, ans)
        if f"« {ex['statement']} »" not in ex["prompt"]:
            err("implication_incoherente", ex, "énoncé absent de l'invite")
        cx.statements[split].add(f(ex["statement"]))
        cx.groups[split].add(ex["group"])
    elif kind == "plan_outils":
        try:
            plan = json.loads(ans)
        except ValueError:
            return
        for step in plan:
            t, args = step.get("outil"), step.get("arguments", {})
            if t not in cx.sigs or not set(args) <= set(cx.sigs[t]):
                err("plan_outil_inconnu", ex, step)
            for k in ("sovereign", "emetteur"):
                if k in args and args[k] not in cx.sov_ids:
                    err("plan_souverain_inconnu", ex, args[k])
        cx.plans[split].add((fact.get("sovereign_id"), fact.get("plan")))


def v3_leaks(cx: V3Context, errors) -> None:
    for kind, t in cx.templates.items():
        both = t["train"] & t["eval"]
        if both:
            errors["formulation_d_evaluation_en_entrainement"].append({"kind": kind, "ex": sorted(both)[:5]})
    for code, a, b in (("fuite_enonce_implication", cx.statements["train"], cx.statements["eval"]),
                       ("fuite_groupe_implication", cx.groups["train"], cx.groups["eval"]),
                       ("fuite_publication_date", cx.date_pubs["train"], cx.date_pubs["eval_publication"]),
                       ("fuite_acte_date", cx.date_acts["train"], cx.date_acts["eval_acte"]),
                       ("fuite_plan_outils", cx.plans["train"], cx.plans["eval"])):
        if a & b:
            errors[code].append({"n": len(a & b), "ex": [str(x) for x in sorted(a & b, key=str)[:5]]})


def audit_sft(d: Path, seq: int, max_new: int, tokenizer=None, v3: bool = False) -> dict:
    from karolin.evaluation.grounded_eval import PARAPHRASES_TEST
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    wit = {r["id"]: dict(r) for r in con.execute("SELECT * FROM witness")}
    test_templates = {re.sub(r"\{id\}", "", q) for qs in PARAPHRASES_TEST.values() for q in qs}
    errors, counts, seen = collections.defaultdict(list), collections.Counter(), {}
    pubs = {"train": set(), "eval": set()}
    wits = {"train": set(), "eval": set()}
    lengths = {"train": [], "eval": []}
    cx = V3Context(con) if v3 else None

    def err(code, ex, detail=""):
        errors[code].append({"id": ex.get("id"), "detail": str(detail)[:200]})

    for split in ("train", "eval"):
        for line in (d / f"{split}.jsonl").open(encoding="utf-8"):
            ex = json.loads(line)
            kind, ans = ex["kind"], ex["answer"]
            counts[f"{split}/{kind}"] += 1
            key = hashlib.sha1((ex["prompt"] + "\x00" + ans).encode()).hexdigest()
            if key in seen:
                err("doublon_exact", ex, seen[key])
            seen[key] = ex["id"]
            ev, q = split_prompt(ex["prompt"])
            if cx is not None:
                cx.contract(ex, err)
            if tokenizer is not None:
                n_p = len(tokenizer(ex["prompt"])["input_ids"])
                n_a = len(tokenizer(" " + ans)["input_ids"]) + 1
                lengths[split].append(n_p + n_a)
                if n_p + n_a > seq + 1:
                    err("troncature", ex, f"{n_p}+{n_a} > {seq + 1}")
                if n_a > max_new:
                    err("reponse_trop_longue_pour_l_evaluation", ex, f"{n_a} > {max_new}")
            if kind in ("lecture", "absent", "autre_temoin", "premisse"):
                wid = ex["witness_id"]
                wits[split].add(wid)
                if (split == "eval") != bool(bucket(wid, 10)):
                    err("fuite_temoin", ex, wid)
                if split == "train" and re.sub(re.escape(wid), "", q) in test_templates:
                    err("formulation_B2_en_entrainement", ex, q)
                ev_wid, vals = parse_notice(ev)
                if vals.pop("_lignes_orphelines", None):
                    err("valeur_sur_plusieurs_lignes", ex)
                w = wit.get(ev_wid)
                if w is None:
                    err("temoin_de_la_preuve_inconnu", ex, ev_wid)
                    continue
                for f, v in vals.items():
                    truth = sov.get(w["sovereign_id"]) if f == "sovereign" else (str(w[f]).strip() if w[f] is not None else "")
                    if v != truth:
                        err("preuve_desaccordee_avec_la_memoire", ex, f"{f}: {v!r} ≠ {truth!r}")
                f = ex["field"]
                if kind == "lecture":
                    m = LECTURE.match(ans)
                    if not m or m["id"] != wid or ev_wid != wid or vals.get(f) != m["val"]:
                        err("lecture_incoherente", ex, ans)
                elif kind == "absent":
                    if ans not in (ABSTAIN, "La preuve fournie ne l'indique pas.") or f in vals or ev_wid != wid:
                        err("abstention_incoherente", ex, f"{f} présent" if f in vals else ans)
                elif kind == "autre_temoin":
                    m = OTHER.match(ans)
                    if not m or m["id"] != wid or m["other"] != ev_wid or ev_wid == wid:
                        err("refus_autre_temoin_incoherent", ex, ans)
                elif kind == "premisse":
                    m = PREMISE.match(ans)
                    if not m or m["id"] != wid or m["val"] != vals.get("support") or "papyrus" in m["val"].lower():
                        err("premisse_incoherente", ex, ans)
            elif kind in V3_KINDS:
                if cx is None:
                    err("forme_v3_sans_audit_v3", ex, kind)
                else:
                    check_v3(ex, split, ev, err, cx)
            else:                                           # formes littérature
                pubs[split].update(ex.get("publications", []))
                ps = parse_passages(ev)
                if not ps:
                    err("preuve_litterature_illisible", ex)
                    continue
                target = ex.get("target", "")
                hits = [(k, p) for k, p in ps.items() if target and target.lower() in p["text"].lower()]
                if kind == "citation_litt":
                    m = LIT_CITE.match(ans)
                    if not m or int(m["k"]) not in ps or target not in ps[int(m["k"])]["text"] \
                            or ps[int(m["k"])]["page"] != m["page"] or ps[int(m["k"])]["ref"] != m["ref"] or len(hits) != 1:
                        err("citation_incoherente", ex, ans)
                elif kind == "extrait_litt":
                    m = LIT_QUOTE.match(ans)
                    if not m or int(m["k"]) not in ps or m["q"] not in ps[int(m["k"])]["text"] \
                            or ps[int(m["k"])]["page"] != m["page"] or target.lower() not in m["q"].lower():
                        err("extrait_incoherent", ex, ans)
                    n_sent = sum(len(re.findall(re.escape(target.lower()), p["text"].lower())) for _, p in ps.items())
                    if n_sent != 1:
                        err("extrait_ambigu", ex, f"{n_sent} occurrences de « {target} »")
                elif kind == "absent_litt":
                    if hits:
                        err("abstention_litt_incoherente", ex, f"« {target} » présent dans [{hits[0][0]}]")
                else:
                    err("forme_inconnue", ex, kind)
    if cx is not None:
        v3_leaks(cx, errors)
    leak_w = wits["train"] & wits["eval"]
    leak_p = pubs["train"] & pubs["eval"]
    if leak_w:
        errors["fuite_temoin_entre_partitions"].append({"n": len(leak_w), "ex": sorted(leak_w)[:5]})
    if leak_p:
        errors["fuite_publication_entre_partitions"].append({"n": len(leak_p), "ex": sorted(leak_p)[:5]})

    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None
    return {"dossier": str(d), "comptes": dict(sorted(counts.items())),
            "erreurs": {k: {"n": len(v), "exemples": v[:5]} for k, v in sorted(errors.items())},
            "n_erreurs": sum(len(v) for v in errors.values()),
            "longueur_jetons": {s: {"p50": q(v, .5), "p95": q(v, .95), "max": q(v, 1.0)} for s, v in lengths.items() if v},
            "fenetre": seq, "budget_generation": max_new}


def audit_corpus(d: Path, sample_clean: int = 2000) -> dict:
    stats, hashes, pubs = {}, {}, collections.defaultdict(set)
    dup_within, dup_across = collections.Counter(), collections.Counter()
    short, empty, low_legible, hyph, spaces, chars_before, chars_after = (collections.Counter() for _ in range(7))
    from karolin.training.text_corpus import legible
    for split in ("train", "val", "test"):
        n = 0
        for i, line in enumerate((d / f"{split}.jsonl").open(encoding="utf-8")):
            r = json.loads(line)
            n += 1
            t = r.get("text") or ""
            if not t.strip():
                empty[split] += 1
                continue
            body = t.split("\n", 1)[1] if "\n" in t else t      # sans l'en-tête bibliographique répété
            h = hashlib.sha1(re.sub(r"\s+", " ", body.lower()).strip().encode()).hexdigest()
            if h in hashes:
                (dup_within if hashes[h] == split else dup_across)[split] += 1
            else:
                hashes[h] = split
            if len(body.split()) < 30:
                short[split] += 1
            if r.get("kind") == "littérature":
                pubs[r["ref"]["publication_id"]].add(split)
                if legible(body) < 0.75:
                    low_legible[split] += 1
            hyph[split] += len(re.findall(r"[a-zà-öø-ÿœ]- +[a-zà-öø-ÿœ]", t))
            spaces[split] += len(re.findall(r"[ \t ]{2,}", t))
            if i < sample_clean:
                chars_before[split] += len(t)
                chars_after[split] += len(clean_text(t))
        stats[split] = n
    shared = {p: sorted(s) for p, s in pubs.items() if len(s) > 1}
    return {"dossier": str(d), "segments": stats,
            "erreurs": {"publication_dans_plusieurs_partitions": len(shared),
                        "doublon_exact_entre_partitions": dict(dup_across), "segment_vide": dict(empty)},
            "n_erreurs": len(shared) + sum(dup_across.values()) + sum(empty.values()),
            "mesures": {"doublon_exact_dans_la_partition": dict(dup_within), "segments_de_moins_de_30_mots": dict(short),
                        "segments_lisibilite_inferieure_a_0_75": dict(low_legible),
                        "cesures_de_fin_de_ligne": dict(hyph), "espaces_multiples": dict(spaces),
                        "gain_de_caracteres_par_clean_text_echantillon": {
                            s: round(1 - chars_after[s] / max(1, chars_before[s]), 4) for s in chars_before}},
            "exemples_publications_partagees": dict(list(shared.items())[:5])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sft", default=str(ROOT / "data" / "training" / "grounded_sft"))
    ap.add_argument("--corpus", default="")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="")
    ap.add_argument("--v3", action="store_true", help="contrat d'évaluation et formes v3 (karolin.training.sft_v3)")
    a = ap.parse_args(argv)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    res = {"sft": audit_sft(Path(a.sft), a.seq, a.max_new, tok, v3=a.v3)}
    if a.corpus:
        res["corpus"] = audit_corpus(Path(a.corpus))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
