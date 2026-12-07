"""Détecteur d'antériorités : la littérature date-t-elle trop tard la première apparition d'un usage ?

1. Dans toute la littérature, relève les **affirmations de première attestation** : phrase avec un
   indice (« pour la première fois », « apparaît », « n'est pas connu avant », « le plus ancien »,
   « erstmals », « zuerst », « first appears », « earliest »…), une notion du domaine (lexique de
   `novelty`) et une année ou un souverain.
2. Dans la mémoire exacte, calcule la **plus ancienne attestation datée** de la même notion :
   types de sceaux (description, légende, forme ; années du catalogue), témoins (support, matière,
   état du sceau ; année de l'acte), actes des éditions (traits du formulaire ; année estimée).
3. Quand la mémoire contient une attestation **antérieure de plus de 5 ans** à l'année affirmée,
   le couple (affirmation, attestation) devient un candidat d'antériorité, avec les deux références.

Ce n'est pas une découverte : la notion repérée par mots peut ne pas être la même chose (une
« couronne » d'un buste n'est pas la couronne fleurdelisée dont parle l'auteur), l'année de
l'attestation peut être celle d'une copie, la date affirmée peut porter sur un autre territoire.
Le candidat dit où regarder ; l'étude tranche, pièces en main.

Usage : python -m karolin.knowledge.anteriority  → research/knowledge/anteriority_candidates.json
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

from karolin.knowledge.entities import fold, sovereigns_in
from karolin.knowledge.novelty import CONCEPT_RE

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "research" / "knowledge" / "anteriority_candidates.json"
PRIVATE = ROOT / "data" / "knowledge" / "anteriority_claims.jsonl"

FIRST_CUE = re.compile(
    r"pour la premiere fois|la premiere fois|le plus ancien|la plus ancienne|les plus anciens|les plus anciennes|"
    r"premier exemple|premiers exemples|premiere attestation|premier temoignage|apparai(?:t|ssent|tra)|"
    r"n'(?:est|sont) pas (?:connue?s? |attestee?s? )?(?:avant|anterieure?s? a)|pas avant|"
    r"des (?:le regne|l'annee|l'an)\b|inaugur\w*|introdui\w*|"
    r"erstmals|zum ersten mal|zuerst|altest\w*|fruhest\w*|"
    r"first appear\w*|for the first time|the earliest|earliest known|first attested|not before")
YEAR_RE = re.compile(r"\b(5\d\d|6\d\d|7\d\d|8\d\d|9\d\d|1[0-3]\d\d)\b")
# notions retenues : objets et usages observables dans la mémoire
# notions à date d'apparition significative (les usages ubiquitaires — cire, date, invocation — sont exclus)
CONCEPTS = ["contre-sceau", "intaille", "cristal", "plomb", "or", "buste", "couronne", "sceptre", "trone",
            "lauree", "lys", "globe", "monogramme", "lacs"]
ROYAL = re.compile(r"\b(?:roi|rois|royal\w*|reine|rex|regis|konig\w*|kaiser\w*|king\w*|queen|emperor\w*|empereur\w*|imperial\w*|souverain\w*|herrscher\w*)\b")


def near(fs: str, a: int, rx: re.Pattern, window: int = 90) -> bool:
    lo, hi = max(0, a - window), a + window
    return bool(rx.search(fs[lo:hi]))


def literature_claims(con) -> list[dict]:
    out = []
    from karolin.knowledge.scan import clean, load_tiers, sentences
    tiers = load_tiers()
    for pid, page, label, text in con.execute("SELECT publication_id, page, label, text FROM literature_page"):
        if tiers.get((pid, page)) == "hors_sujet":
            continue
        ft = fold(text or "")
        if not FIRST_CUE.search(ft):
            continue
        for s in sentences(clean(text)):
            fs = fold(s)
            m = FIRST_CUE.search(fs)
            if not m:
                continue
            if not (ROYAL.search(fs) or sovereigns_in(fs)):
                continue
            concepts = [c for c in CONCEPTS if c in CONCEPT_RE and near(fs, m.start(), CONCEPT_RE[c])]
            years = [int(y.group(0)) for y in YEAR_RE.finditer(fs) if abs(y.start() - m.start()) <= 90 and int(y.group(0)) >= 500]
            if not concepts or not years:
                continue
            out.append({"publication_id": pid, "page": page, "label": label, "cue": m.group(0), "concepts": concepts,
                        "years": years, "sovereigns": sorted(sovereigns_in(fs)), "snippet": s[:300]})
    return out


def memory_attestations(con) -> dict[str, list[dict]]:
    """notion → attestations datées dans la mémoire exacte (triées par année)."""
    att: dict[str, list[dict]] = {c: [] for c in CONCEPTS}

    def add(text: str, year: int | None, ref: dict):
        if not year:
            return
        f = fold(text or "")
        for c in CONCEPTS:
            if c in CONCEPT_RE and CONCEPT_RE[c].search(f):
                att[c].append(dict(ref, year=year))
    for sid, num, sov, years, form, desc, legend, note in con.execute(
            "SELECT id, num, sovereign_id, years, form_dim, description, legend, note FROM seal_type"):
        ys = [int(y) for y in re.findall(r"\d{3,4}", years or "")]
        add(" ".join(x for x in (form, desc, note) if x) + (" legende" if legend else ""), min(ys) if ys else None,
            {"source": "catalogue Douët d'Arcq", "id": sid, "num": num, "sovereign": sov, "years": years})
    for wid, sov, year, support, material, seal in con.execute(
            "SELECT id, sovereign_id, year, support, material, seal_status FROM witness WHERE is_original=1"):
        add(" ".join(x for x in (support, material) if x), year, {"source": "témoin Karolin (original)", "id": wid, "sovereign": sov})
    from karolin.knowledge.patterns import acts_population, FORMULA_FEATURES
    concept_of = {"recog_recognovi": "recognition", "recog_ad_vicem": "recognition", "dat_incarnationis": "datation",
                  "inv_trinitas": "invocation", "inv_dei_salvatoris": "invocation", "arenga_si": "arenga",
                  "corrob_nominis_karactere": "monogramme", "signum_formula": "monogramme", "corrob_bulla": "plomb",
                  "recog_subscripsi": "souscription", "corrob_sigillum": "cire"}
    for a in acts_population(con):
        if not a.get("year"):
            continue
        for f in a["features"]:
            c = concept_of.get(f)
            if c in att:
                att[c].append({"source": "acte d'édition", "id": a["id"], "publication_id": a["publication_id"],
                               "number": a["number"], "page": a["page"], "issuer": a["issuer"], "year": a["year"],
                               "trait": FORMULA_FEATURES[f][1]})
    for c in att:
        att[c].sort(key=lambda r: r["year"])
    return att


def run() -> dict:
    con = sqlite3.connect(DB)
    t0 = time.time()
    claims = literature_claims(con)
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    with PRIVATE.open("w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    att = memory_attestations(con)
    dyn = {sid: d for sid, d in con.execute("SELECT id, dynasty FROM sovereign")}
    cands = []
    for i, c in enumerate(claims):
        claimed = min(c["years"])
        for concept in c["concepts"]:
            earlier = [a for a in att.get(concept, []) if a["year"] < claimed - 5]
            dyns = {dyn.get(sv) for sv in c["sovereigns"] if dyn.get(sv)}
            if dyns:   # l'affirmation porte sur une dynastie : seules ses attestations comptent
                earlier = [a for a in earlier if dyn.get(a.get("sovereign") or a.get("issuer")) in dyns]
            else:      # sans souverain nommé : attestations des 150 ans qui précèdent seulement
                earlier = [a for a in earlier if a["year"] >= claimed - 150]
            if not earlier:
                continue
            pub = con.execute("SELECT title, authors, year FROM publication WHERE id=?", (c["publication_id"],)).fetchone()
            cands.append({"notion": concept, "annee_affirmee": claimed, "affirmation": {
                "publication_id": c["publication_id"], "page": c["page"], "label": c["label"], "indice": c["cue"],
                "souverains": c["sovereigns"], "titre": pub[0] if pub else None, "auteurs": pub[1] if pub else None,
                "annee_publication": pub[2] if pub else None},
                "plus_ancienne_attestation_memoire": earlier[0], "attestations_anterieures": len(earlier),
                "ecart_ans": claimed - earlier[0]["year"],
                "enonce": (f"Une publication associe « {concept} » à {claimed} avec un indice de première attestation "
                           f"(« {c['cue']} ») ; la mémoire contient {len(earlier)} attestation(s) antérieure(s), la plus "
                           f"ancienne en {earlier[0]['year']} ({earlier[0]['source']} {earlier[0]['id']}).")})
    # un candidat par (notion, publication, page) ; les écarts les plus nets d'abord, mais bornés
    seen, uniq = set(), []
    for c in sorted(cands, key=lambda x: (x["ecart_ans"], x["notion"])):
        k = (c["notion"], c["affirmation"]["publication_id"], c["affirmation"]["page"])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    res = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
           "affirmations_de_premiere_attestation": len(claims),
           "attestations_memoire": {k: len(v) for k, v in att.items()},
           "candidats": len(uniq),
           "avertissement": ("rapprochement lexical : la notion, l'année et le territoire doivent être vérifiés pièces en "
                             "main (copie tardive, autre objet, autre royaume) ; un candidat n'est pas une découverte"),
           "liste": uniq}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("seconds", "affirmations_de_premiere_attestation", "attestations_memoire", "candidats")},
                     ensure_ascii=False, indent=1))
    for c in r["liste"][:12]:
        print("-", c["notion"], c["annee_affirmee"], "→", c["plus_ancienne_attestation_memoire"]["year"],
              c["plus_ancienne_attestation_memoire"]["source"], c["plus_ancienne_attestation_memoire"]["id"], "|",
              (c["affirmation"]["auteurs"] or "")[:30], c["affirmation"]["annee_publication"], "p.", c["affirmation"]["label"] or c["affirmation"]["page"])
