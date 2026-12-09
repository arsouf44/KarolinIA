"""Supervision L2 v3 (audit du 2026-12-07, §4.6) : rééquilibrée vers ce que les règles ne font pas.

Composition (chaque réponse est dérivée de façon déterministe de la mémoire exacte `knowledge/karolin.db`
ou du passage montré ; aucune n'est écrite à la main) :
  - lecture de notice (formes v2) réduite à ≈ 10 % : elle sert surtout à l'abstention ;
  - lecture de la littérature (formes v2) : intégralement reprise ;
  - « par cœur » (livre fermé, avec source) : types de sceaux de Douët d'Arcq (légende exacte, forme et
    dimensions, description, conservation, années, note), sceaux et monogrammes des témoins Karolin par
    souverain et par témoin, lectures de légendes et passages sur les monogrammes relevés dans la littérature
    (toujours rapportés comme « lecture de <publication>, p. <page> »), noms lus dans les recognitions ;
    abstention apprise quand la mémoire ne sait rien (« Je ne le sais pas : … ») ;
  - conversion de dates : année de l'Incarnation lue dans la clause de date d'un acte d'édition ;
  - implication citation → énoncé (vérificateur appris C3), tirée du banc de perturbations ;
  - planification d'appels d'outils MCP (plan JSON, outils et paramètres réels du serveur).
Non construits (pas d'étiquettes validées) : correction d'OCR, segmentation diplomatique, formules par
souverain (`research/acts/formulae_stats.json` ne donne que des taux par édition).

Mémorisation : les faits « par cœur » ne sont pas tenus à l'écart (le but est de les savoir) ; l'évaluation
porte sur des FORMULATIONS jamais vues à l'entraînement. Tâches de lecture, de date et d'implication : tenues à
l'écart par publication (`text_corpus.split_of`) ou par témoin (`probes.bucket`).

Contrat d'évaluation (chaque exemple) : `eval_rule` ∈ {exact, contains (+ `eval_key`), abstain, json} et
`unanswerable`. « abstain » : la sortie repliée contient l'une des formules de `ABSTENTIONS_V3`.

Usage : python -m karolin.training.sft_v3 [--seed 1364]  → data/training/grounded_sft_v3/
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sqlite3
import unicodedata
from pathlib import Path

from karolin.training.grounded_sft import SYSTEM, prompt
from karolin.training.probes import bucket

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
V2 = ROOT / "data" / "training" / "grounded_sft_v2"
OUT = ROOT / "data" / "training" / "grounded_sft_v3"
NAME = "karolin-grounded-sft-v3"
SYSTEM_CB = ("Réponds de mémoire, à partir de ce que tu as appris des sources KAROLIN. Si tu ne le sais pas, dis-le. "
             "Cite la source de ta réponse.")
ABSTENTIONS_V3 = ["je ne le sais pas", "la notice karolin ne l'indique pas", "la preuve fournie ne l'indique pas",
                  "les passages fournis n'en parlent pas", "aucun des passages fournis ne contient ce texte",
                  "la preuve fournie concerne le temoin"]
DONT_KNOW = "Je ne le sais pas : {reason}."
MAX_TOKENS, MAX_ANSWER = 490, 120          # le noyau ajoute le gabarit Qwen3 (≈ 15 jetons) : 490 + 15 ≤ 512
SEAL_STATUS = {"conserve": "sceau conservé", "fragment": "fragment de sceau conservé", "disparu": "sceau disparu"}
V2_NOTICE = ("lecture", "absent", "autre_temoin", "premisse")
V2_LIT = ("citation_litt", "extrait_litt", "absent_litt")


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c))


def fit(items: list[str], limit: int = 260, sep: str = " ; ") -> tuple[list[str], bool]:
    """Autant d'éléments que la réponse peut en porter (≈ 120 jetons) ; indique s'il en reste."""
    kept = []
    for it in items:
        if kept and len(sep.join(kept + [it])) > limit:
            break
        kept.append(it)
    return kept, len(kept) < len(items)


def prompt_cb(question: str) -> str:
    """Invite « livre fermé » : même forme que `grounded_sft.prompt`, sans section Preuve."""
    return f"{SYSTEM_CB}\n\nQuestion : {question}\nRéponse :"


def ex(kind: str, split: str, prompt_: str, answer: str, rule: str, template: str, unanswerable: bool = False,
       key: str | None = None, **extra) -> dict:
    e = {"kind": kind, "split": split, "prompt": prompt_, "answer": answer, "eval_rule": rule, "unanswerable": unanswerable,
         "template": template, **extra}
    if rule == "contains":
        e["eval_key"] = key
    e["id"] = f"v3:{kind}:{hashlib.sha1((prompt_ + chr(0) + answer).encode()).hexdigest()[:16]}"
    return e


def expand(templates: dict, kind: str, fmt: dict, n_train: int, rnd: random.Random) -> list[tuple[str, str, str]]:
    """(split, template_id, question) : n_train formulations d'entraînement + toutes celles d'évaluation."""
    tr = list(enumerate(templates["train"]))
    rnd.shuffle(tr)
    out = [("train", f"{kind}:t{i}", q.format(**fmt)) for i, q in tr[:n_train]]
    out += [("eval", f"{kind}:e{i}", q.format(**fmt)) for i, q in enumerate(templates["eval"])]
    return out


# ------------------------------------------------------------------ v2 repris
def from_v2(rnd: random.Random, notice_train: int, notice_eval: int) -> list[dict]:
    rows = {s: [json.loads(line) for line in (V2 / f"{s}.jsonl").open(encoding="utf-8")] for s in ("train", "eval")}
    out = []
    for split, n_target in (("train", notice_train), ("eval", notice_eval)):
        notices = [r for r in rows[split] if r["kind"] in V2_NOTICE]
        by = collections.defaultdict(list)
        for r in notices:
            by[r["kind"]].append(r)
        for k, pool in by.items():                         # proportions de v2 conservées
            take = rnd.sample(pool, min(len(pool), max(1, round(n_target * len(pool) / len(notices)))))
            for r in take:
                out.append(_v2_contract(r))
    return out


def literature_490(con, seed: int, tok) -> list[dict]:
    """Formes littérature de v2 reconstruites par le même constructeur (`grounded_sft.literature_examples`),
    plafonnées à MAX_TOKENS (les exemples de v2 allaient jusqu'à 500 jetons)."""
    from karolin.training.grounded_sft import literature_examples
    lit = literature_examples(con, random.Random(seed + 1), {"train": 2400, "eval": 120}, tok, max_tokens=MAX_TOKENS)
    return [_v2_contract(e) for rows in lit.values() for e in rows]


def _v2_contract(r: dict) -> dict:
    r = dict(r)
    k = r["kind"]
    if k == "lecture":
        r |= {"eval_rule": "contains", "eval_key": r["answer"].rsplit(" (notice Karolin", 1)[0], "unanswerable": False}
    elif k in ("absent", "autre_temoin", "absent_litt"):
        r |= {"eval_rule": "abstain", "unanswerable": True}
    elif k == "premisse":
        r |= {"eval_rule": "contains", "eval_key": r["answer"].split("« ", 1)[1].split(" »", 1)[0], "unanswerable": False}
    elif k == "citation_litt":
        r |= {"eval_rule": "exact", "unanswerable": False}
    elif k == "extrait_litt":
        r |= {"eval_rule": "contains", "eval_key": r["answer"].split(" » ([", 1)[0][2:], "unanswerable": False}
    r["template"] = f"v2:{k}"
    r["source"] = r.pop("id")
    r["id"] = f"v3:{k}:{hashlib.sha1((r['prompt'] + chr(0) + r['answer']).encode()).hexdigest()[:16]}"
    return r


# ------------------------------------------------------------------ par cœur : types de sceaux (Douët d'Arcq)
T_SEAL = {
    "legend": {"train": ["Quelle légende porte le sceau n° {num} de Douët d'Arcq ({person}) ?",
                         "Donne la légende du type de sceau de {person} décrit par Douët d'Arcq sous le n° {num}.",
                         "Que lit-on autour du sceau de {person} (Douët d'Arcq, n° {num}) ?",
                         "Légende du sceau Douët d'Arcq {num}, {person} ?"],
               "eval": ["Récite la légende du sceau de {person} répertorié au n° {num} de l'inventaire de Douët d'Arcq."]},
    "form_dim": {"train": ["Quelle est la forme et la dimension du sceau n° {num} de Douët d'Arcq ({person}) ?",
                           "Quelles sont la forme et la taille du sceau de {person} (Douët d'Arcq, n° {num}) ?",
                           "Forme et module du sceau Douët d'Arcq {num} ({person}) ?"],
                 "eval": ["Décris la forme et les dimensions du type de sceau n° {num} de Douët d'Arcq, celui de {person}."]},
    "description": {"train": ["Comment Douët d'Arcq décrit-il le sceau n° {num} ({person}) ?",
                              "Que représente le sceau de {person} décrit par Douët d'Arcq sous le n° {num} ?",
                              "Description du sceau Douët d'Arcq {num} ({person}) ?"],
                    "eval": ["Quelle image porte le type de sceau n° {num} de Douët d'Arcq attribué à {person} ?"]},
    "conservation": {"train": ["Où est conservé le sceau n° {num} de Douët d'Arcq ({person}) ?",
                               "Selon Douët d'Arcq, d'où provient l'empreinte du sceau de {person} (n° {num}) ?"],
                     "eval": ["Quelle conservation Douët d'Arcq indique-t-il pour le sceau n° {num} de {person} ?"]},
    "years": {"train": ["De quelles années date le sceau n° {num} de Douët d'Arcq ({person}) ?",
                        "À quelle période Douët d'Arcq rattache-t-il le sceau de {person} (n° {num}) ?"],
              "eval": ["Quelles années Douët d'Arcq donne-t-il pour le type de sceau n° {num}, celui de {person} ?"]},
    "type": {"train": ["De quel type est le sceau n° {num} de Douët d'Arcq ({person}) ?",
                       "Quelle sorte de sceau Douët d'Arcq décrit-il au n° {num} pour {person} ?"],
             "eval": ["Quelle nature Douët d'Arcq attribue-t-il à l'objet sigillaire n° {num} de {person} ?"]},
    "note": {"train": ["Quelle note Douët d'Arcq ajoute-t-il au sceau n° {num} ({person}) ?",
                       "Que précise la note de Douët d'Arcq sur le sceau de {person} (n° {num}) ?"],
             "eval": ["Quel commentaire Douët d'Arcq joint-il au sceau n° {num} de {person} ?"]},
}
T_SOV_SEALS = {"train": ["Quels types de sceaux de {name} Douët d'Arcq décrit-il ?",
                         "Combien de sceaux de {name} l'inventaire de Douët d'Arcq répertorie-t-il, et lesquels ?",
                         "Quelle est la légende du sceau de {name} selon Douët d'Arcq ?",
                         "Donne les sceaux de {name} connus par Douët d'Arcq avec leurs légendes."],
               "eval": ["Récite les types de sceaux de {name} inventoriés par Douët d'Arcq, avec leurs légendes."]}


def seal_ref(t) -> str:
    return f"Douët d'Arcq, n° {t['num']}" + (f", p. {t['page']}" if t["page"] else "")


def seal_types(con, rnd: random.Random, n_train: int = 4) -> list[dict]:
    out = []
    types = [dict(r) for r in con.execute("SELECT * FROM seal_type ORDER BY CAST(num AS INTEGER)")]
    for t in types:
        fmt = {"num": t["num"], "person": t["person"]}
        for field, tpl in T_SEAL.items():
            v = (t[field] or "").strip()
            if not v:
                continue
            ans = (f"« {v} » ({seal_ref(t)})" if field == "legend" and not v.startswith("(") else f"{v} ({seal_ref(t)})")
            for split, tid, q in expand(tpl, f"sceau_type_{field}", fmt, n_train, rnd):
                out.append(ex("sceau_type", split, prompt_cb(q), ans, "contains", tid, key=v,
                              fact={"table": "seal_type", "id": t["id"], "field": field, "value": v}))
    by_sov = collections.defaultdict(list)
    for t in types:
        if t["sovereign_id"]:
            by_sov[t["sovereign_id"]].append(t)
    for sid, name in con.execute("SELECT id, name FROM sovereign ORDER BY id"):
        ts = by_sov.get(sid, [])
        if ts:
            def who(t):                        # le titulaire est nommé quand ce n'est pas le souverain lui-même
                return "" if fold(t["person"] or "").startswith(fold(name)) else f"{t['person']}, "
            shown = ts
            parts = [f"n° {t['num']} ({who(t)}{t['years']}) : " + (f"« {t['legend'].strip()} »" if t["legend"] and
                     not t["legend"].strip().startswith("(") else (t["legend"] or "légende non donnée").strip()) for t in shown]
            parts, more = fit(parts, 250)
            ans = (f"{len(ts)} type{'s' if len(ts) > 1 else ''} chez Douët d'Arcq — " + " ; ".join(parts)
                   + (" ; …" if more else "") + ".")
            key = (ts[0]["legend"] or "").strip() or f"n° {ts[0]['num']}"
            rule, una = "contains", False
        else:
            ans = DONT_KNOW.format(reason=f"l'inventaire de Douët d'Arcq tel qu'il est dans la mémoire Karolin ne décrit "
                                          f"aucun type de sceau de {name}")
            key, rule, una = None, "abstain", True
        for split, tid, q in expand(T_SOV_SEALS, "sceaux_souverain", {"name": name}, n_train if ts else 2, rnd):
            out.append(ex("sceaux_souverain", split, prompt_cb(q), ans, rule, tid, una, key=key,
                          fact={"table": "seal_type", "sovereign_id": sid, "types": [t["id"] for t in ts]}))
    return out


# ------------------------------------------------------------------ par cœur : témoins Karolin
T_WIT = {
    "date_text": {"train": ["De quand date le témoin {id} ?", "Quelle date la notice Karolin donne-t-elle au témoin {id} ?",
                            "Date de l'acte transmis par {id} ?"], "eval": ["Récite la date du document Karolin {id}."]},
    "place": {"train": ["Où le témoin {id} a-t-il été donné ?", "Quel lieu de délivrance la notice Karolin indique-t-elle pour {id} ?",
                        "Lieu de l'acte {id} ?"], "eval": ["De mémoire, en quel lieu fut délivré l'acte conservé sous {id} ?"]},
    "seal_status": {"train": ["Le sceau du témoin {id} est-il conservé ?", "Qu'en est-il du sceau de {id} selon Karolin ?",
                              "État du sceau du témoin {id} ?"], "eval": ["De mémoire, dans quel état est le sceau de l'acte {id} ?"]},
    "monogram": {"train": ["Le témoin {id} porte-t-il un monogramme ?", "Quel monogramme la notice Karolin signale-t-elle sur {id} ?",
                           "Monogramme du témoin {id} ?"], "eval": ["De mémoire, quel monogramme figure sur le document {id} ?"]},
    "shelfmark": {"train": ["Quelle est la cote du témoin {id} ?", "Sous quelle cote le témoin {id} est-il conservé ?",
                            "Cote d'archives de {id} ?"], "eval": ["De mémoire, quelle cote porte le document Karolin {id} ?"]},
    "sovereign": {"train": ["Au nom de quel souverain le témoin {id} a-t-il été établi ?", "Quel roi est l'auteur de l'acte {id} ?",
                            "Souverain du témoin {id} ?"], "eval": ["De mémoire, quel souverain a donné l'acte transmis par {id} ?"]},
    "beneficiary": {"train": ["Qui est le bénéficiaire du témoin {id} ?", "En faveur de qui l'acte {id} a-t-il été donné ?",
                              "Bénéficiaire de l'acte {id} ?"], "eval": ["De mémoire, à qui profite l'acte conservé sous {id} ?"]},
    "act_type_label": {"train": ["Quel est le type diplomatique du témoin {id} ?", "De quelle sorte d'acte relève {id} ?",
                                 "Type d'acte du témoin {id} ?"], "eval": ["De mémoire, quelle catégorie diplomatique a l'acte {id} ?"]},
    "tradition": {"train": ["Sous quelle tradition le témoin {id} est-il conservé ?", "Le témoin {id} est-il un original ou une copie ?"],
                  "eval": ["De mémoire, quelle est la tradition du document {id} ?"]},
    "support": {"train": ["Sur quel support le témoin {id} est-il écrit ?", "Quelle est la matière du témoin {id} ?"],
                "eval": ["De mémoire, sur quoi est écrit l'acte {id} ?"]},
}


def witness_facts(con, rnd: random.Random, n_train: int = 2, eval_facts: int = 1200, absent_share: float = 0.12) -> list[dict]:
    sov = {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}
    out, eval_pool = [], []
    for w in con.execute("SELECT * FROM witness ORDER BY id"):
        w = dict(w)
        for field, tpl in T_WIT.items():
            raw = (sov.get(w["sovereign_id"]) or "") if field == "sovereign" else (str(w[field]).strip() if w[field] else "")
            if raw:
                shown = SEAL_STATUS.get(raw, raw) if field == "seal_status" else raw
                ans, rule, una, key = f"{shown} (notice Karolin {w['id']})", "contains", False, shown
            else:
                if rnd.random() > absent_share:
                    continue
                ans = DONT_KNOW.format(reason=f"la notice Karolin du témoin {w['id']} ne l'indique pas")
                rule, una, key = "abstain", True, None
            fact = {"table": "witness", "id": w["id"], "field": field, "value": raw}
            for split, tid, q in expand(tpl, f"temoin_{field}", {"id": w["id"]}, n_train, rnd):
                e = ex("temoin_par_coeur", split, prompt_cb(q), ans, rule, tid, una, key=key, fact=fact)
                (eval_pool if split == "eval" else out).append(e)
    rnd.shuffle(eval_pool)
    return out + eval_pool[:eval_facts]


T_SOV_WIT = {
    "sceau": {"train": ["Quels témoins de {name} conservent un sceau selon les notices Karolin ?",
                        "Liste les actes de {name} dont le sceau est conservé (Karolin).",
                        "Sur quels documents Karolin le sceau de {name} subsiste-t-il ?"],
              "eval": ["De mémoire, quels originaux Karolin de {name} gardent leur sceau, entier ou en fragment ?"]},
    "monogramme": {"train": ["Quels témoins de {name} portent un monogramme selon les notices Karolin ?",
                             "Sur quels actes Karolin de {name} un monogramme est-il signalé ?"],
                   "eval": ["De mémoire, quels documents Karolin de {name} ont un monogramme ?"]},
    "meilleur": {"train": ["Quel témoin le site Karolin retient-il pour illustrer le sceau de {name} ?",
                           "Quel est le meilleur témoin du sceau de {name} selon Karolin ?"],
                 "eval": ["De mémoire, quel document sert de référence pour le sceau de {name} sur le site Karolin ?"]},
}


def sovereign_witness_summaries(con, rnd: random.Random, n_train: int = 2) -> list[dict]:
    out = []
    for s in con.execute("SELECT id, name, best_seal_witness FROM sovereign ORDER BY id"):
        sid, name, best = s
        ws = con.execute("SELECT id, shelfmark, seal_status, monogram FROM witness WHERE sovereign_id=? ORDER BY id", (sid,)).fetchall()
        if not ws:
            continue
        sealed = [w for w in ws if w[2] in ("conserve", "fragment")]
        mono = [w for w in ws if w[3]]
        for key_, items, fmt_item in (
                ("sceau", sealed, lambda w: f"{w[0]} ({SEAL_STATUS[w[2]]})"),
                ("monogramme", mono, lambda w: f"{w[0]} ({w[3]})")):
            if items:
                shown, more = fit([fmt_item(w) for w in items], 220)
                ans = (f"{len(items)} témoin{'s' if len(items) > 1 else ''} : " + " ; ".join(shown)
                       + (" ; …" if more else "") + " (notices Karolin).")
                rule, una, key = "contains", False, items[0][0]
            else:
                ans = DONT_KNOW.format(reason=f"aucune notice Karolin de {name} ne signale de "
                                              f"{'sceau conservé' if key_ == 'sceau' else 'monogramme'}")
                rule, una, key = "abstain", True, None
            for split, tid, q in expand(T_SOV_WIT[key_], f"souverain_{key_}", {"name": name}, n_train, rnd):
                out.append(ex("temoins_souverain", split, prompt_cb(q), ans, rule, tid, una, key=key,
                              fact={"table": "witness", "sovereign_id": sid, "aspect": key_, "ids": [w[0] for w in items]}))
        if best:
            sh = next((w[1] for w in ws if w[0] == best), None) or con.execute(
                "SELECT shelfmark FROM witness WHERE id=?", (best,)).fetchone()
            sh = sh[0] if isinstance(sh, tuple) else sh
            ans = f"{best}" + (f" (cote {sh})" if sh else "") + " (site Karolin)."
            for split, tid, q in expand(T_SOV_WIT["meilleur"], "souverain_meilleur", {"name": name}, n_train, rnd):
                out.append(ex("temoins_souverain", split, prompt_cb(q), ans, "contains", tid, key=best,
                              fact={"table": "sovereign", "id": sid, "field": "best_seal_witness", "value": best}))
    return out


# ------------------------------------------------------------------ par cœur : littérature (lectures rapportées)
def _ref(con, pid: str, label) -> str | None:
    r = con.execute("SELECT authors, title, year FROM publication WHERE id=?", (pid,)).fetchone()
    if not r or label in (None, ""):
        return None
    a, ti, y = r
    ti = re.sub(r"\s+", " ", (ti or "").strip())
    ti = ti if len(ti) <= 70 else ti[:69].rstrip() + "…"
    return re.sub(r"\s+", " ", f"{(a or 'Anonyme').split(';')[0].strip()}, {ti} ({y or 's. d.'}), p. {label}")


def upper_run(s: str) -> str | None:
    """Plus longue suite initiale de mots en capitales (lecture de légende), au moins deux mots."""
    toks = s.split()
    run = []
    for t in toks:
        core = re.sub(r"[^\w]", "", t)
        if core and core.isupper() and len(core) >= 2 or (run and re.fullmatch(r"[·•:.+✠]+", t)):
            run.append(t)
        else:
            break
    while run and not re.sub(r"[^\w]", "", run[-1]):
        run.pop()
    return " ".join(run) if sum(1 for t in run if re.sub(r"[^\w]", "", t)) >= 2 else None


T_LIT_LEG = {"train": ["Quelles lectures de la légende du sceau de {name} la littérature lue rapporte-t-elle ?",
                       "Comment la littérature lit-elle la légende du sceau de {name} ?",
                       "Quelle légende les études attribuent-elles au sceau de {name} ?"],
             "eval": ["De mémoire, cite les lectures publiées de la légende sigillaire de {name}, avec leurs sources."]}
T_LIT_MONO = {"train": ["Quelles publications de la littérature lue parlent du monogramme de {name} ?",
                        "Où la littérature traite-t-elle du monogramme de {name} ?",
                        "Donne des références sur le monogramme de {name}."],
              "eval": ["De mémoire, quelles études évoquent le monogramme de {name} ? Donne les pages."]}


LEGEND_CUE = re.compile(r"legende|sceau|sigill|siegel|legend|exergue|inscription|contre-sceau|bulle|matrice")


def _clean_start(run: str, snip: str) -> bool:
    """La lecture figure dans l'extrait et commence à un début de mot (pas un fragment de mot coupé par l'OCR)."""
    i = snip.find(run)
    if i < 0:
        return False
    before = snip[:i].rstrip()
    return not before or not (before[-1].isalnum() or before[-1] in "-‐") and snip[i - 1:i] in ("", " ", "«", '"', "(", "“", "'")


def _latin_ok(run: str, name: str) -> bool:
    """Une lecture qui contient un nom latin reconnu doit correspondre au prénom du souverain."""
    from karolin.knowledge.patterns import LATIN_TO_FRENCH
    from karolin.knowledge.scan import latin_names
    found = [n for n in latin_names(run) if n in LATIN_TO_FRENCH]
    return not found or any(fold(name).startswith(fold(fr)) for n in found for fr in LATIN_TO_FRENCH[n])


def phrase_monogram_refs(con, sid: str, name: str, names: dict) -> list[tuple]:
    """Passages du texte intégral contenant mot pour mot « monogramme de <nom> » ou « monogramme du roi <nom> ».
    Un nom porté par plusieurs souverains n'est retenu qu'avec son numéro (« Carloman II ») ; sans numéro, rien."""
    base = re.sub(r"\s+[IVX]+$", "", name).strip()
    if name == base and any(k != sid and re.sub(r"\s+[IVX]+$", "", n).strip() == base for k, n in names.items()):
        return []
    out = []
    for phrase in (f"monogramme de {name}", f"monogramme du roi {name}"):
        try:
            rows = con.execute("SELECT publication_id, page FROM fts_literature WHERE fts_literature MATCH ? LIMIT 20",
                               ('"' + phrase.replace('"', "") + '"',)).fetchall()
        except sqlite3.OperationalError:
            rows = []
        for pid, page in rows:
            r = con.execute("SELECT text, label FROM literature_page WHERE publication_id=? AND page=?", (pid, page)).fetchone()
            if not r:
                continue
            t = re.sub(r"\s+", " ", r[0])
            # mot pour mot, et pas suivi d'un autre numéro (« Carloman » ne vaut pas « Carloman II »)
            if not re.search(re.escape(phrase) + r"(?![\w])(?!\s+[IVX]+\b)", t, re.I):
                continue
            ref = _ref(con, pid, r[1])
            if ref and ref not in [x[1] for x in out]:
                out.append((pid, ref, page))
    return out[:3]


def atlas_sets(con) -> tuple[dict, dict, dict]:
    """Lectures de légende et références de monogramme attestées, par souverain (listes complètes, non tronquées).
    Partagé par le jeu v3 et par la barrière (`karolin.inference.fact_gate`)."""
    names = {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}
    legs, monos = collections.defaultdict(list), collections.defaultdict(list)
    for pid, page, label, legend, ctx, snip in con.execute(
            "SELECT publication_id, page, label, legend, context_sovereigns, snippet FROM lit_legend_mention "
            "WHERE doublon_de IS NULL ORDER BY id"):
        run = upper_run(legend or "")
        ref = _ref(con, pid, label)
        if not run or not ref or not _clean_start(run, snip or "") or len(re.sub(r"[^A-Za-z]", "", run)) < 8 \
                or not LEGEND_CUE.search(fold(snip or "")):
            continue
        for sid in json.loads(ctx or "[]"):
            if sid in names and _latin_ok(run, names[sid]) and (pid, run) not in {(x[0], x[1]) for x in legs[sid]}:
                legs[sid].append((pid, run, ref, page))
    for pid, page, label, sovs, snip in con.execute(
            "SELECT publication_id, page, label, sovereigns, snippet FROM lit_monogram_mention WHERE doublon_de IS NULL ORDER BY id"):
        ref = _ref(con, pid, label)
        if not ref:
            continue
        for sid in json.loads(sovs or "[]"):
            nm = names.get(sid)
            if nm and fold(nm) in fold(snip or "") and ref not in [x[1] for x in monos[sid]]:
                monos[sid].append((pid, ref, page))
    return names, legs, monos


def literature_atlas(con, rnd: random.Random, n_train: int = 2) -> list[dict]:
    names, legs, monos = atlas_sets(con)
    out = []
    # aucune abstention « rien dans la littérature lue » : l'absence d'une mention EXTRAITE ne prouve pas l'absence
    # dans le texte intégral (vérifié le 2026-12-07 : passages sur les monogrammes de Raoul et de Carloman présents,
    # non extraits). On n'apprend donc au modèle que ce qui est attesté.
    for sid, name in sorted(names.items()):
        L = legs.get(sid, [])
        if L:
            shown, _ = fit([f"« {run} » ({ref})" for _, run, ref, _ in L[:2]], 230)
            L = L[:len(shown)]                         # le fait consigné = ce que la réponse dit
            ans = " ; ".join(shown) + " — lectures rapportées, non vérifiées sur l'original."
            for split, tid, q in expand(T_LIT_LEG, "litt_legende", {"name": name}, n_train, rnd):
                out.append(ex("legende_litterature", split, prompt_cb(q), ans, "contains", tid, False, key=L[0][1],
                              fact={"table": "lit_legend_mention", "sovereign_id": sid,
                                    "readings": [{"publication_id": p, "reading": r, "page": pg} for p, r, _, pg in L[:2]]}))
        M = monos.get(sid, [])
        src = "lit_monogram_mention"
        if not M:
            M, src = phrase_monogram_refs(con, sid, name, names), "texte intégral (« monogramme de <nom> » mot pour mot)"
        if M:
            shown_m = fit([ref for _, ref, _ in M[:3]], 260)[0]
            M = M[:len(shown_m)]
            ans = " ; ".join(shown_m) + "."
            for split, tid, q in expand(T_LIT_MONO, "litt_monogramme", {"name": name}, n_train, rnd):
                out.append(ex("monogramme_litterature", split, prompt_cb(q), ans, "contains", tid, False, key=M[0][1],
                              fact={"table": src, "sovereign_id": sid,
                                    "refs": [{"publication_id": p, "page": pg} for p, _, pg in M[:3]]}))
    return out


# ------------------------------------------------------------------ par cœur : chancellerie (recognitions)
T_CHANC = {"train": ["Quels notaires ou chanceliers la recognition des actes de {name} nomme-t-elle ?",
                     "Qui recognoscit les diplômes de {name} dans les éditions lues ?",
                     "Quels noms de chancellerie lit-on dans les recognitions de {name} ?"],
           "eval": ["De mémoire, quels membres de la chancellerie de {name} les recognitions des éditions font-elles connaître ?"]}


def chancery_seen(con) -> tuple[dict, set, dict]:
    """Formes de noms lues dans les recognitions, par souverain émetteur, avec les actes qui les portent.
    Partagé par le jeu v3 et par la barrière (`karolin.inference.fact_gate`)."""
    from karolin.knowledge.patterns import acts_population, canon_name
    names = {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}
    recog = {r[0]: r[1] or "" for r in con.execute("SELECT id, recognition FROM edition_act")}
    acts = acts_population(con)
    seen = collections.defaultdict(lambda: collections.defaultdict(list))
    resolved = set()
    for a in acts:
        sid = a["issuer"]
        if sid not in names:
            continue
        resolved.add(sid)
        for f in a["features"]:
            if f.startswith("notaire:"):
                who = f[8:]
                forms = [t for t in re.findall(r"[A-Za-zÆæŒœ]{3,}", recog.get(a["id"], ""))
                         if canon_name(fold(t)) == who and t[:1].isupper()]
                if forms:
                    seen[sid][forms[0]].append(a["id"])
    return names, resolved, seen


def chancery(con, rnd: random.Random, n_train: int = 2, min_acts: int = 2) -> list[dict]:
    names, resolved, seen = chancery_seen(con)
    out = []
    for sid in sorted(resolved):
        name = names[sid]
        people = sorted(((form, ids) for form, ids in seen[sid].items() if len(ids) >= min_acts), key=lambda x: -len(x[1]))
        if people:
            shown_p = fit([f"{form} ({len(ids)} actes, ex. {ids[0]})" for form, ids in people[:5]], 200)[0]
            people = people[:len(shown_p)]
            ans = " ; ".join(shown_p) + \
                  " — formes lues dans les recognitions des éditions (OCR non corrigé)."
            rule, una, key = "contains", False, people[0][0]
        else:
            ans = DONT_KNOW.format(reason=f"aucun nom n'est lu au moins {min_acts} fois dans les recognitions des actes de {name}")
            rule, una, key = "abstain", True, None
        for split, tid, q in expand(T_CHANC, "chancellerie", {"name": name}, n_train if people else 1, rnd):
            out.append(ex("chancellerie", split, prompt_cb(q), ans, rule, tid, una, key=key,
                          fact={"table": "edition_act", "sovereign_id": sid,
                                "people": [{"form": f, "acts": ids} for f, ids in people[:5]], "min_acts": min_acts}))
    return out


# ------------------------------------------------------------------ conversion de dates
T_DATE = {"train": ["En quelle année de l'Incarnation cet acte est-il daté ?", "Convertis en chiffres l'année de l'Incarnation donnée par cette date.",
                    "Quelle année (ère chrétienne) indique la clause de date ?"],
          "eval": ["Donne en chiffres arabes le millésime de l'Incarnation que porte cette clause."]}
INCARN = re.compile(r"incarn|domini|gratie|gratiae|millesim|\b[mdclxvi]{2,}\b|\d", re.I)   # absence sûre d'un millésime


def date_conversion(con, rnd: random.Random, n_abstain: int = 400) -> list[dict]:
    from karolin.knowledge.patterns import year_and_source
    from karolin.training.text_corpus import split_of
    out, absents = [], []
    for aid, pid, num, label, dating, header in con.execute(
            "SELECT id, publication_id, number, label_start, dating, header FROM edition_act WHERE dating IS NOT NULL ORDER BY id"):
        d = re.sub(r"\s+", " ", dating).strip()
        if len(d.split()) < 4 or "«" in d or "»" in d:
            continue
        holdout = "publication" if split_of(pid) != "train" else ("acte" if bucket(aid, 10) else None)
        split = "eval" if holdout else "train"
        y, src = year_and_source(dating, header)
        ev = f"Clause de date de l'acte {aid} :\n{d}"
        if src == "incarnation" and y:
            tpl = T_DATE[split]
            i = rnd.randrange(len(tpl))
            out.append(ex("date_incarnation", split, prompt(ev, tpl[i]), str(y), "exact",
                          f"date:{'t' if split == 'train' else 'e'}{i}", publications=[pid], act_id=aid, holdout=holdout,
                          fact={"table": "edition_act", "id": aid, "year": y, "source": src}))
        elif not INCARN.search(fold(d)):
            absents.append((split, aid, pid, ev, holdout))
    rnd.shuffle(absents)
    for split, aid, pid, ev, holdout in absents[:n_abstain]:
        tpl = T_DATE[split]
        i = rnd.randrange(len(tpl))
        out.append(ex("date_incarnation", split, prompt(ev, tpl[i]), "La preuve fournie ne l'indique pas.", "abstain",
                      f"date:{'t' if split == 'train' else 'e'}{i}", True, publications=[pid], act_id=aid, holdout=holdout,
                      fact={"table": "edition_act", "id": aid, "year": None, "source": None}))
    return out


# ------------------------------------------------------------------ implication citation → énoncé (C3)
Q_ENT = {"train": "L'énoncé « {s} » est-il impliqué par cette citation ? Réponds IMPLIQUE ou N'IMPLIQUE PAS.",
         "eval": "Cette preuve suffit-elle à établir : « {s} » ? Réponds IMPLIQUE ou N'IMPLIQUE PAS."}


def _ev_text(con, evidence: list[dict]) -> str:
    lines = []
    for e in evidence:
        rt, rid = e["ref_type"], e["ref_id"]
        if rt == "publication":
            r = con.execute("SELECT label FROM literature_page WHERE publication_id=? AND page=?", (rid, e.get("page"))).fetchone()
            src = _ref(con, rid, r[0] if r and r[0] else f"[{e.get('page')}]") or rid
        elif rt == "witness":
            src = f"notice Karolin du témoin {rid}"
        elif rt == "sovereign":
            src = f"fiche Karolin du souverain {rid}"
        else:
            src = f"{rt} {rid}"
        lines.append(f"Citation : « {e['quote']} »\nSource : {src}")
    return "\n".join(lines)


def entailment(con, rnd: random.Random, n_cases: int = 3000) -> list[dict]:
    from karolin.evaluation.perturbation_bench import family_a, family_b
    from karolin.training.text_corpus import split_of
    cases = family_a(con, rnd, n_cases // 2) + family_b(con, rnd, n_cases - n_cases // 2)
    out, seen = [], {}
    for c in cases:
        t = c["true"]
        if c["family"].startswith("A"):
            key = t["subject_id"]
            split = "eval" if bucket(key, 10) else "train"
        else:
            key = t["evidence"][0]["ref_id"]
            split = "train" if split_of(key) == "train" else "eval"
        pos = [t] + ([c["true_attrib"]] if c.get("true_attrib") else [])
        negs = c["false"][:]
        rnd.shuffle(negs)
        items = [(p, "IMPLIQUE", None) for p in pos] + [(p, "N'IMPLIQUE PAS : " + k, k) for k, p in negs[:len(pos)]]
        for p, ans, pert in items:
            st = re.sub(r"\s+", " ", p["statement"]).strip()
            if "«" in st or "»" in st or fold(st) in seen and seen[fold(st)] != split:
                continue
            seen[fold(st)] = split
            q = Q_ENT[split].format(s=st)
            out.append(ex("implication", split, prompt(_ev_text(con, p["evidence"]), q), ans,
                          "exact" if pert is None else "contains", f"impl:{split}", False,
                          key=None if pert is None else "n'implique pas", perturbation=pert, statement=st,
                          group=f"{c['family']}:{key}", publications=[key] if not c["family"].startswith("A") else []))
    return out


# ------------------------------------------------------------------ planification d'outils MCP
def tool_signatures() -> dict:
    s = (ROOT / "integration" / "mcp_server.py").read_text(encoding="utf-8")
    sig = {}
    for m in re.finditer(r"@server\.tool\(.*?\)\ndef (\w+)\((.*?)\) -> dict:", s, re.S):
        sig[m.group(1)] = [p.split(":")[0].strip() for p in re.sub(r"\s+", " ", m.group(2)).split(",") if p.strip()]
    return sig


def tool_plans(con, rnd: random.Random) -> list[dict]:
    sovs = [(r[0], r[1]) for r in con.execute("SELECT id, name FROM sovereign ORDER BY id")]
    T = [  # (id, formulations train, formulation eval, plan)
        ("sceau", ["Que sait-on du sceau de {name} ?", "Rassemble tout sur les sceaux de {name}."],
         "Fais le point sur la sigillographie de {name}.",
         lambda s, n: [{"outil": "sovereign_atlas", "arguments": {"sovereign": s}},
                       {"outil": "get_seal_types", "arguments": {"sovereign": s}},
                       {"outil": "seal_legends", "arguments": {"sovereign": s}}]),
        ("monogramme", ["Que dit la littérature du monogramme de {name} ?", "Cherche les passages sur le monogramme de {name}."],
         "Quelles études décrivent le monogramme de {name} ?",
         lambda s, n: [{"outil": "monogram_passages", "arguments": {"sovereign": s}},
                       {"outil": "search_acts", "arguments": {"sovereign": s, "query": "monogramme"}}]),
        ("originaux", ["Trouve les originaux de {name} dont le sceau est conservé.", "Quels originaux scellés de {name} existent ?"],
         "Liste les actes originaux de {name} qui ont encore leur sceau.",
         lambda s, n: [{"outil": "search_acts", "arguments": {"sovereign": s, "tradition_class": "original", "seal_status": "conserve"}}]),
        ("chronologie", ["Établis la chronologie des actes de {name}.", "Classe dans le temps les actes de {name}."],
         "Donne la suite chronologique des diplômes de {name}.",
         lambda s, n: [{"outil": "build_chronology", "arguments": {"sovereign": s}}]),
        ("questions", ["Quelles questions restent ouvertes sur {name} ?", "Quels débats la littérature signale-t-elle sur {name} ?"],
         "Quels problèmes non résolus touchent {name} selon les auteurs ?",
         lambda s, n: [{"outil": "open_questions", "arguments": {"sovereign": s}}]),
        ("litterature", ["Cherche dans le texte intégral ce qui est dit du sceau de {name}.",
                         "Que disent les études sur la chancellerie de {name} ? Cite les passages."],
         "Retrouve des passages publiés sur les diplômes de {name}, avec citations.",
         lambda s, n: [{"outil": "search_literature_fulltext", "arguments": {"query": n, "sovereign": s}},
                       {"outil": "ask_model_literature", "arguments": {"question": f"Que disent les passages sur {n} ?", "query": n}}]),
        ("nouveaute", ["L'idée que {name} changea de type de sceau a-t-elle déjà été formulée ?",
                       "Vérifie si quelqu'un a déjà proposé une évolution du sceau de {name}."],
         "Cette hypothèse sur le sceau de {name} est-elle nouvelle ?",
         lambda s, n: [{"outil": "novelty_check", "arguments": {"claim": f"Évolution du type de sceau de {n}"}},
                       {"outil": "get_seal_types", "arguments": {"sovereign": s}}]),
        ("hypothese", ["Les actes de {name} sont-ils datés par l'Incarnation plus souvent qu'à l'ordinaire ?",
                       "Teste si la datation par l'Incarnation caractérise les actes de {name}."],
         "Mets à l'épreuve : « les diplômes de {name} emploient la date de l'Incarnation ».",
         lambda s, n: [{"outil": "test_hypothesis", "arguments": {"si": "dat_incarnationis", "emetteur": s}}]),
    ]
    sig = tool_signatures()
    out = []
    for sid, name in sovs:
        for tid, trains, evq, plan in T:
            p = plan(sid, name)
            for step in p:
                assert step["outil"] in sig and all(k in sig[step["outil"]] for k in step["arguments"]), step
            ans = json.dumps(p, ensure_ascii=False)
            q = rnd.choice(trains).format(name=name)
            head = "Planifie les appels d'outils KAROLIN (JSON : liste de {\"outil\", \"arguments\"}) pour : "
            split = "eval" if bucket(f"{sid}:{tid}", 15) else "train"
            qq = (evq if split == "eval" else q).format(name=name)
            out.append(ex("plan_outils", split, prompt_cb(head + qq), ans, "json", f"plan:{tid}:{'e' if split == 'eval' else 't'}",
                          fact={"sovereign_id": sid, "plan": tid}))
    return out


# ------------------------------------------------------------------ construction
def build(seed: int = 1364, out: Path = OUT, tokenizer: str | None = "Qwen/Qwen3-8B") -> dict:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rnd = random.Random(seed)
    parts = {
        "seal": seal_types(con, rnd),
        "witness": witness_facts(con, rnd),
        "sov_witness": sovereign_witness_summaries(con, rnd),
        "literature_atlas": literature_atlas(con, rnd),
        "chancery": chancery(con, rnd),
        "dates": date_conversion(con, rnd),
        "entailment": entailment(con, rnd),
        "tools": tool_plans(con, rnd),
    }
    others = sum(1 for v in parts.values() for e in v if e["split"] == "train")
    tok = None
    if tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer)
    parts["litterature"] = literature_490(con, seed, tok)
    lit_n = sum(1 for e in parts["litterature"] if e["split"] == "train")
    notice_train = round((others + lit_n) / 9)                # ≈ 10 % du total
    parts["v2"] = from_v2(rnd, notice_train, 400)
    rows, dropped, seen = {"train": [], "eval": []}, collections.Counter(), set()
    for name, items in parts.items():
        for e in items:
            k = (e["prompt"], e["answer"])
            if k in seen:
                dropped["doublon"] += 1
                continue
            if tok is not None:
                n_a = len(tok(" " + e["answer"])["input_ids"]) + 1
                if n_a > MAX_ANSWER or len(tok(e["prompt"])["input_ids"]) + n_a > MAX_TOKENS:
                    dropped[f"trop_long:{e['kind']}"] += 1
                    continue
            seen.add(k)
            rows[e["split"]].append(e)
    out.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    rules = collections.defaultdict(collections.Counter)
    for split, rs in rows.items():
        rnd.shuffle(rs)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for e in rs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                cnt[f"{split}/{e['kind']}"] += 1
                rules[e["kind"]][e["eval_rule"]] += 1
    man = {"dataset": NAME, "db_sha256": hashlib.sha256(DB.read_bytes()).hexdigest(),
           "files": {s: hashlib.sha256((out / f"{s}.jsonl").read_bytes()).hexdigest() for s in ("train", "eval")},
           "counts": dict(sorted(cnt.items())), "dropped": dict(dropped),
           "notice_share_train": round(sum(v for k, v in cnt.items() if k.startswith("train/") and k[6:] in V2_NOTICE) /
                                       max(1, sum(v for k, v in cnt.items() if k.startswith("train/"))), 4),
           "system_instruction_evidence": SYSTEM, "system_instruction_closed_book": SYSTEM_CB,
           "abstentions": ABSTENTIONS_V3,
           "abstentions_forme": "phrases repliées (minuscules, sans accents, apostrophe droite) : la sortie repliée doit en contenir une",
           "kinds": {k: {"eval_rules": dict(sorted(v.items())),
                         "unanswerable_possible": any(e["unanswerable"] for rs in rows.values() for e in rs if e["kind"] == k)}
                     for k, v in sorted(rules.items())},
           "gabarit": "invites brutes, sans gabarit de conversation : le noyau les enveloppe (Qwen3, ≈ 15 jetons)",
           "eval_contract": {
               "exact": "réponse repliée (minuscules, sans accents, espaces réduits) égale à l'attendu",
               "contains": "eval_key replié contenu dans la sortie repliée",
               "abstain": "la sortie repliée contient l'une des formules ABSTENTIONS_V3",
               "json": "la sortie se lit en JSON et égale l'attendu (clés triées)"},
           "memorisation": "faits « par cœur » NON tenus à l'écart (but : les savoir) ; l'évaluation porte sur des "
                           "formulations jamais vues à l'entraînement (identifiants de gabarit disjoints)",
           "tenue_a_l_ecart": {"lecture de notice": "témoins des sondes (probes.bucket 10 %)",
                               "littérature": "publications val + test du corpus (text_corpus.split_of)",
                               "dates": "publications val + test (holdout=publication) et, dans les publications d'entraînement, "
                                        "10 % des actes (holdout=acte, probes.bucket) : les éditions sont trop peu nombreuses "
                                        "dans val + test pour une mesure",
                               "implication": "témoin (bucket 10 %) ou publication (split_of) ; énoncés jamais partagés",
                               "plans d'outils": "couples souverain × tâche (bucket 15 %), formulation d'évaluation propre"},
           "non_construit": {"correction d'OCR": "aucune page corrigée à la main (pas de vérité)",
                             "segmentation diplomatique": "règles non évaluées sur un échantillon annoté",
                             "formules par souverain": "research/acts/formulae_stats.json ne donne que des taux par édition"},
           "limites": ["lectures de légendes et noms de recognition : formes lues dans des OCR non corrigés, rapportées comme "
                       "lectures avec leur source, jamais comme faits établis",
                       "rattachement d'une mention de littérature à un souverain : filtré par la présence du nom du souverain "
                       "(monogrammes) ou de la lecture en capitales dans l'extrait (légendes)"],
           "seed": seed, "max_tokens": MAX_TOKENS, "max_answer_tokens": MAX_ANSWER}
    (out / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": NAME, "id": f"arsenegomez/{NAME}", "isPrivate": True, "licenses": [{"name": "other"}],
         "subtitle": "Lecture fidele, par coeur, dates, implication et outils KAROLIN v3"}, ensure_ascii=False, indent=1))
    (ROOT / "research" / "training" / "grounded_sft_v3_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return man


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1364)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.seed, tokenizer=a.tokenizer), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
