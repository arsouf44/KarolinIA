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
    ev = prompt.split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0]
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


def audit_sft(d: Path, seq: int, max_new: int, tokenizer=None) -> dict:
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
    a = ap.parse_args(argv)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    res = {"sft": audit_sft(Path(a.sft), a.seq, a.max_new, tok)}
    if a.corpus:
        res["corpus"] = audit_corpus(Path(a.corpus))
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
