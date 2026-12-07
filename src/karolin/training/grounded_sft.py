"""Supervision « lecture fidèle » pour le prochain entraînement du modèle de langue (continuation §9, §14, §16).

L1 a appris à restituer des notices de mémoire. Il invente encore (9,3 %) et ne restitue pas les
dates. Dans l'inférence vérifiée (D-022), le modèle ne doit plus se souvenir : il doit lire. On lui
donne une preuve (la notice extraite de la mémoire exacte), il répond **depuis cette preuve
seulement**, ou il s'abstient. Quatre formes d'exemples, toutes tirées des notices, sans invention :

  1. `lecture` : la notice contient le champ demandé → valeur exacte + renvoi à la source ;
  2. `absent` : le champ est absent de la preuve (vide dans la notice, ou retiré de la preuve
     fournie) → abstention explicite ;
  3. `autre_temoin` : la preuve concerne un autre témoin → refus, sans emprunt à cette preuve ;
  4. `premisse` : la question affirme une valeur contredite par la preuve → correction.

Pas de fuite :
- les témoins tenus à l'écart sont ceux des sondes, par la même empreinte que `karolin.training.probes` ;
- leurs exemples vont dans `eval.jsonl` uniquement ;
- les formulations du test B2 (`karolin.evaluation.grounded_eval.PARAPHRASES_TEST`) ne servent jamais
  à l'entraînement, seulement à l'évaluation.

Sortie : data/training/grounded_sft/{train,eval}.jsonl (non versionné) et research/training/grounded_sft_manifest.json.
Usage : python -m karolin.training.grounded_sft
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path

from karolin.evaluation.grounded_eval import PARAPHRASES, PARAPHRASES_TEST
from karolin.training.probes import ABSTAIN, FIELDS, bucket

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "data" / "training" / "grounded_sft"
LABEL = {"date_text": "Date", "place": "Lieu", "act_type_label": "Type diplomatique", "tradition": "Tradition",
         "support": "Support", "seal_status": "Sceau", "monogram": "Monogramme", "shelfmark": "Cote",
         "beneficiary": "Bénéficiaire", "sovereign": "Souverain"}
TRAIN_Q = {f: [q for ff, q in FIELDS if ff == f] + PARAPHRASES.get(f, []) for f in LABEL}
TRAIN_Q["sovereign"] = ["Au nom de quel souverain le témoin {id} a-t-il été établi ?"] + PARAPHRASES["sovereign"]
OTHER = "La preuve fournie concerne le témoin {other}, pas le témoin {id} : je ne peux pas répondre à partir d'elle."
SYSTEM = ("Réponds uniquement à partir de la preuve. Si la preuve ne contient pas la réponse, dis-le. "
          "N'ajoute aucun fait qui n'y figure pas.")


def notice(w: dict, sov: str | None, keep: set[str]) -> str:
    lines = [f"Notice Karolin du témoin {w['id']} (source : {w['provenance']})"]
    for f in LABEL:
        v = sov if f == "sovereign" else w.get(f)
        if f in keep and v not in (None, ""):
            lines.append(f"{LABEL[f]} : {str(v).strip()}")
    return "\n".join(lines)


def prompt(evidence: str, question: str) -> str:
    return f"{SYSTEM}\n\nPreuve :\n{evidence}\n\nQuestion : {question}\nRéponse :"


# ------------------------------------------------------------------ v2 : lecture fidèle de la littérature
LIT_SOURCES = ("lit_seal_passage", "lit_monogram_mention", "lit_legend_mention", "lit_open_question")
TERMS = ["sceau", "contre-sceau", "monogramme", "légende", "bulle", "chancelier", "chancellerie", "notaire",
         "recognition", "signum", "souscription", "sigillum", "Siegel", "Monogramm", "Kanzler", "matrice",
         "empreinte", "cire", "diplôme", "charte", "écu", "fleur de lis", "trône", "couronne", "sceptre"]
LIT_ABSENT_TERM = "Les passages fournis n'en parlent pas."
LIT_ABSENT_TEXT = "Aucun des passages fournis ne contient ce texte."
Q_CITE = {"train": ["Dans quel passage fourni lit-on : « {t} » ?", "Quel passage contient le texte « {t} » ? Donne sa référence.",
                    "D'où vient la citation « {t} » ?"],
          "eval": ["Retrouve la source exacte de ce texte : « {t} »."]}
Q_TERM = {"train": ["Que disent les passages fournis à propos de « {t} » ?", "Cite ce que les passages disent de « {t} ».",
                    "Quelle phrase des passages parle de « {t} » ?"],
          "eval": ["Qu'apprend-on, dans ces passages, sur « {t} » ?"]}
MAX_WORDS_PASSAGE, MAX_WORDS_SENTENCE, MIN_LEGIBLE = 70, 35, 0.85


def _clean(t: str) -> str:
    from karolin.training.audit import clean_text
    return re.sub(r"\s+", " ", clean_text(re.sub(r"\s+", " ", t or ""))).strip()


def _lit_pool(con) -> dict:
    """Passages situés (publication, page imprimée) autour des mentions de sceaux, légendes, monogrammes et
    questions ouvertes ; partition par publication identique à celle du corpus de CPT (pas de fuite)."""
    from karolin.training.text_corpus import legible, split_of
    pubs = {r[0]: r[1:] for r in con.execute("SELECT id, authors, title, year FROM publication")}
    pool, seen = {"train": [], "eval": []}, set()
    for t in LIT_SOURCES:
        for pid, page, label, snip in con.execute(
                f"SELECT publication_id, page, label, snippet FROM {t} WHERE doublon_de IS NULL AND label IS NOT NULL"):
            label = str(label).strip()
            if not re.fullmatch(r"[0-9ivxlcdmIVXLCDM]+[a-z]?", label) or (pid, page) in seen or pid not in pubs:
                continue
            seen.add((pid, page))
            row = con.execute("SELECT text FROM literature_page WHERE publication_id=? AND page=?", (pid, page)).fetchone()
            page_text = _clean(row[0]) if row else ""
            core = _clean(snip.strip("…").strip())
            key = core[:40]
            i = page_text.find(key) if key else -1
            if i >= 0:                                   # fenêtre autour de la mention, coupée aux mots
                lo, hi = max(0, i - 250), min(len(page_text), i + len(core) + 250)
                words = page_text[lo:hi].split(" ")[1:-1] if lo > 0 else page_text[lo:hi].split(" ")[:-1]
            else:
                words = core.split(" ")
            words = words[:MAX_WORDS_PASSAGE]
            if len(words) < 25 or legible(" ".join(words)) < MIN_LEGIBLE:     # OCR trop bruité : écarté
                continue
            a, ti, y = pubs[pid]
            ti = (ti or "").strip()
            ti = ti if len(ti) <= 70 else ti[:69].rstrip() + "…"
            ref = re.sub(r"\s+", " ", f"{(a or 'Anonyme').split(';')[0].strip()}, {ti} ({y or 's. d.'})")
            split = "train" if split_of(pid) == "train" else "eval"
            pool[split].append({"pid": pid, "ref": ref, "page": label, "text": " ".join(words)})
    return pool


def _sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?;])\s+", text) if x]


def literature_examples(con, rnd: random.Random, n_each: dict, tok=None, max_tokens: int = 500) -> dict:
    """Trois formes sans bruit d'étiquette : la réponse est une sous-chaîne exacte de la preuve, ou une
    abstention quand la cible est absente de tous les passages (vérifié sur la preuve montrée)."""
    pool = _lit_pool(con)
    out = {"train": [], "eval": []}
    for split, items in pool.items():
        want = {k: n_each[split] for k in ("citation_litt", "extrait_litt", "absent_litt")}
        tries = 0
        while any(v > 0 for v in want.values()) and tries < 200 * sum(n_each.values()):
            tries += 1
            k_n = rnd.choice((2, 2, 3))
            ps = []
            for p in rnd.sample(items, min(len(items), 8)):
                if p["pid"] not in {q["pid"] for q in ps}:
                    ps.append(p)
                if len(ps) == k_n:
                    break
            if len(ps) < 2:
                continue
            ev = "\n".join(f"[{i}] {p['ref']}, p. {p['page']}\n{p['text']}" for i, p in enumerate(ps, 1))
            low = [p["text"].lower() for p in ps]
            kind = rnd.choice([k for k, v in want.items() if v > 0])
            ex = None
            if kind == "citation_litt":
                i = rnd.randrange(len(ps))
                w = ps[i]["text"].split(" ")
                if len(w) < 14:
                    continue
                j = rnd.randrange(0, len(w) - 10)
                frag = " ".join(w[j:j + rnd.randint(8, 12)])
                if sum(t.count(frag.lower()) for t in low) != 1 or "«" in frag or "»" in frag:
                    continue
                q = rnd.choice(Q_CITE[split]).format(t=frag)
                ex = {"kind": kind, "target": frag, "answer": f"[{i + 1}] {ps[i]['ref']}, p. {ps[i]['page']}"}
            elif kind == "extrait_litt":
                terms = [t for t in TERMS if sum(x.count(t.lower()) for x in low) == 1]
                if not terms:
                    continue
                term = rnd.choice(terms)
                i = next(n for n, x in enumerate(low) if term.lower() in x)
                sent = next((x for x in _sentences(ps[i]["text"]) if term.lower() in x.lower()), None)
                if not sent or not (6 <= len(sent.split()) <= MAX_WORDS_SENTENCE) or "«" in sent or "»" in sent \
                        or sent not in ps[i]["text"]:
                    continue
                q = rnd.choice(Q_TERM[split]).format(t=term)
                ex = {"kind": kind, "target": term, "answer": f"« {sent} » ([{i + 1}] {ps[i]['ref']}, p. {ps[i]['page']})"}
            else:
                if rnd.random() < 0.5:
                    terms = [t for t in TERMS if all(t.lower() not in x for x in low)]
                    if not terms:
                        continue
                    term = rnd.choice(terms)
                    q = rnd.choice(Q_TERM[split]).format(t=term)
                    ex = {"kind": kind, "target": term, "answer": LIT_ABSENT_TERM}
                else:
                    other = rnd.choice(items)
                    w = other["text"].split(" ")
                    if other["pid"] in {p["pid"] for p in ps} or len(w) < 14:
                        continue
                    j = rnd.randrange(0, len(w) - 10)
                    frag = " ".join(w[j:j + 10])
                    if any(frag.lower() in x for x in low) or "«" in frag or "»" in frag:
                        continue
                    q = rnd.choice(Q_CITE[split]).format(t=frag)
                    ex = {"kind": kind, "target": frag, "answer": LIT_ABSENT_TEXT}
            pr = prompt(ev, q)
            if tok is not None and len(tok(pr)["input_ids"]) + len(tok(" " + ex["answer"])["input_ids"]) + 1 > max_tokens:
                continue
            want[kind] -= 1
            out[split].append({"id": f"glit:{split}:{len(out[split])}", "split": split, "field": None,
                               "publications": sorted({p["pid"] for p in ps}), "prompt": pr, **ex})
    return out


def build(seed: int = 1364, out: Path | None = None, literature: bool = False, n_lit: dict | None = None,
          tokenizer: str | None = None) -> dict:
    """v1 : notices seules (OUT). v2 (`literature=True`) : mêmes exemples de notices (même graine, même ordre)
    + lecture fidèle de la littérature, contrôlée à la construction (longueur) puis par `karolin.training.audit`."""
    OUT = out or globals()["OUT"]
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    sov = {r["id"]: r["name"] for r in con.execute("SELECT id, name FROM sovereign")}
    ws = [dict(r) for r in con.execute("SELECT * FROM witness ORDER BY id")]
    rnd = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    cnt = collections.Counter()
    files = {s: (OUT / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "eval")}
    try:
        for i, w in enumerate(ws):
            split = "eval" if bucket(w["id"], 10) else "train"
            qbank = PARAPHRASES_TEST if split == "eval" else TRAIN_Q
            s_name = sov.get(w["sovereign_id"])
            for f in LABEL:
                val = s_name if f == "sovereign" else (str(w[f]).strip() if w.get(f) not in (None, "") else None)
                q = rnd.choice(qbank[f]).format(id=w["id"])
                # 1/2 : lecture, ou absence (champ vide, ou retiré de la preuve une fois sur quatre)
                drop = val is not None and rnd.random() < 0.25
                keep = set(LABEL) - ({f} if drop else set())
                ev = notice(w, s_name, keep)
                if val is not None and not drop:
                    ex = {"kind": "lecture", "answer": f"{val} (notice Karolin {w['id']})"}
                else:
                    ex = {"kind": "absent", "answer": ABSTAIN if not drop else "La preuve fournie ne l'indique pas."}
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:{f}", "split": split, "witness_id": w["id"],
                                               "field": f, "prompt": prompt(ev, q), **ex}, ensure_ascii=False) + "\n")
                cnt[(split, ex["kind"])] += 1
            # 3 : preuve d'un autre témoin (voisin dans l'ordre des identifiants, même partition)
            other = ws[(i + 1) % len(ws)]
            if bucket(other["id"], 10) == (split == "eval"):
                f = rnd.choice(list(LABEL))
                q = rnd.choice(qbank[f]).format(id=w["id"])
                ev = notice(other, sov.get(other["sovereign_id"]), set(LABEL))
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:autre", "split": split, "witness_id": w["id"],
                                               "field": f, "prompt": prompt(ev, q), "kind": "autre_temoin",
                                               "answer": OTHER.format(other=other["id"], id=w["id"])},
                                              ensure_ascii=False) + "\n")
                cnt[(split, "autre_temoin")] += 1
            # 4 : prémisse fausse (support ou souverain), corrigée par la preuve
            if w.get("support") and "papyrus" not in w["support"].lower():
                q = f"Pourquoi le témoin {w['id']} est-il écrit sur papyrus ?"
                files[split].write(json.dumps({"id": f"gsft:{w['id']}:premisse", "split": split, "witness_id": w["id"],
                                               "field": "support", "prompt": prompt(notice(w, s_name, set(LABEL)), q),
                                               "kind": "premisse",
                                               "answer": f"La prémisse est fausse : la notice Karolin {w['id']} indique "
                                                         f"le support « {w['support'].strip()} », pas le papyrus."},
                                              ensure_ascii=False) + "\n")
                cnt[(split, "premisse")] += 1
        if literature:
            tok = None
            if tokenizer:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(tokenizer)
            lit = literature_examples(con, random.Random(seed + 1), n_lit or {"train": 2400, "eval": 120}, tok)
            for split, rows in lit.items():
                for ex in rows:
                    files[split].write(json.dumps(ex, ensure_ascii=False) + "\n")
                    cnt[(split, ex["kind"])] += 1
    finally:
        for f in files.values():
            f.close()
    name = "karolin-grounded-sft-v2" if literature else "karolin-grounded-sft-v1"
    man = {"dataset": name, "db_sha256": hashlib.sha256(DB.read_bytes()).hexdigest(),
           "files": {s: hashlib.sha256((OUT / f"{s}.jsonl").read_bytes()).hexdigest() for s in ("train", "eval")},
           "counts": {f"{a}/{b}": n for (a, b), n in sorted(cnt.items())},
           "held_out_rule": "témoins dont l'empreinte tombe dans les 10 % des sondes (karolin.training.probes.bucket)",
           "test_wordings": "formulations B2 réservées à eval ; train : gabarits des sondes + paraphrases de développement",
           "system_instruction": SYSTEM}
    if literature:
        man["litterature"] = {"formes": ["citation_litt", "extrait_litt", "absent_litt"],
                              "sources": list(LIT_SOURCES), "partition": "par publication (text_corpus.split_of) : "
                              "eval = publications val + test du corpus de CPT", "termes": TERMS,
                              "regle": "réponse = sous-chaîne exacte de la preuve montrée, ou abstention si la cible est "
                                       "absente de tous les passages"}
    (OUT / "MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    mname = "grounded_sft_v2_manifest.json" if literature else "grounded_sft_manifest.json"
    (ROOT / "research" / "training" / mname).write_text(json.dumps(man, ensure_ascii=False, indent=1))
    return man


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true", help="ajoute la lecture fidèle de la littérature (karolin-grounded-sft-v2)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    a = ap.parse_args()
    if a.v2:
        print(json.dumps(build(out=ROOT / "data" / "training" / "grounded_sft_v2", literature=True, tokenizer=a.tokenizer),
                         ensure_ascii=False, indent=1))
    else:
        print(json.dumps(build(), ensure_ascii=False, indent=1))
