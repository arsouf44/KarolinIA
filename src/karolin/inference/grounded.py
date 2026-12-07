"""Réponse vérifiée : aucune affirmation factuelle ne sort sans source contrôlée (continuation §14, §16).

Principe (ARCHITECTURE P1, P4) : les poids d'un modèle de langue ne sont jamais la source d'un fait.
Une question passe par quatre étapes ; chacune peut conduire à l'abstention, jamais à une réponse
devinée.

1. **Entité.** Les identifiants de témoins cités sont cherchés dans la mémoire exacte, tels quels
   ou sous forme de cote (« K 42 C, n° 46 »). Un identifiant inconnu donne `entite_inconnue` : le
   système dit que la mémoire ne contient pas ce témoin, sans rien en affirmer.
2. **Intention.** Le champ demandé (date, lieu, type, tradition, support, sceau, monogramme, cote,
   bénéficiaire, souverain) est reconnu par des indices lexicaux publiés. Une question
   inclassable ou portant sur plusieurs champs donne `question_non_prise_en_charge`. Elle est alors
   renvoyée vers la recherche documentaire ou le moteur de dossiers.
3. **Prémisse.** Si la question affirme une valeur (« écrit sur papyrus », « établi par Louis IX »,
   « daté de 1250 ») que la notice contredit, la prémisse est signalée et corrigée par la source.
   Elle n'est jamais reprise.
4. **Réponse et barrière.** La valeur vient de la notice. Elle forme une proposition dont la preuve
   est une citation de la notice, et le vérificateur V1–V6 la contrôle (existence, citation mot pour
   mot dans la notice brute). Seule une proposition validée sort. Un champ vide donne l'abstention
   explicite « La notice Karolin ne l'indique pas. ».

Le modèle de langue (L1) peut reformuler une réponse validée ou résumer un dossier. Il ne peut pas y
ajouter d'affirmation : `gate_text` retire toute phrase qui n'est pas une proposition validée.

Usage : ``answer(question) -> dict`` ; ``python -m karolin.inference.grounded "question"``.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
ABSTAIN = "La notice Karolin ne l'indique pas."

# indices lexicaux par champ, sur la question normalisée (minuscules, sans accents)
INTENTS = [
    ("monogram", r"\bmonogramm"),
    ("seal_status", r"\bsceau|\bscell|\bsigill|\bbulle\b"),
    ("beneficiary", r"\bbeneficiaire|\ben faveur de qui\b|\bau profit de qui\b|\bdestinataire|\bpour qui\b|\bqui (?:beneficie|recoit)"),
    ("sovereign", r"\bsouverain|\bau nom de quel|\bquel roi\b|\bquelle reine\b|\bquel empereur\b|\bqui a (?:etabli|emis|delivre|octroye|donne)|\bemis par qui|\bauteur de l.acte|\bde quel (?:roi|souverain|regne)"),
    ("shelfmark", r"\bcote\b|\bcotation\b|\bcote d.archives|\breference d.archives|\bsous quelle reference"),
    ("support", r"\bsupport\b|\bmatiere\b|\becrit sur\b|\bsur quoi\b.*\becrit|\bsur quel(?:le)? (?:matiere|support)|\bparchemin|\bpapyrus|\bpapier\b"),
    ("tradition", r"\btradition\b|\boriginal\b|\bcopie\b|\bvidimus\b|\bsous quelle forme\b|\bforme de conservation|\bconserve sous (?:quelle )?forme"),
    ("act_type_label", r"\btype (?:diplomatique|d.acte)|\bnature (?:diplomatique|de l.acte)|\bcategorie diplomatique|\bquel genre d.acte|\bquelle sorte d.acte|\btypologie"),
    ("place", r"\blieu\b|\blocalite\b|\bdans quelle ville\b|\bou (?:a ete|fut) (?:delivre|donne|expedie|redige)|\bou l.acte\b|\bd.ou\b|\bdate de lieu|\bactum\b"),
    ("date_text", r"\bdate\b|\bdatee?\b|\bquand\b|\ben quelle annee|\bde quelle annee|\bquel jour|\bmillesime|\bdate de temps"),
]
FIELD_LABEL = {
    "date_text": "date", "place": "lieu de délivrance", "act_type_label": "type diplomatique",
    "tradition": "tradition", "support": "support", "seal_status": "sceau", "monogram": "monogramme",
    "shelfmark": "cote", "beneficiary": "bénéficiaire", "sovereign": "souverain",
}
SUPPORT_TERMS = {"parchemin": "parchemin", "papyrus": "papyrus", "papier": "papier"}
ID_TOKEN = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+){1,20}\b")   # « BIS-MSAUC-3-Liasse-3-Piece-A-10-d-1315 »
SHELF_TOKEN = re.compile(r"\b([A-Z]{1,4}(?:\s?[A-Z]{1,3})?\s?\d{1,5}\s?[A-Z]?)\s*,\s*n\s*[°o]\s*(\d+\s?(?:bis|ter|[a-z])?)", re.I)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower().replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c))


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


@lru_cache(maxsize=1)
def _index() -> dict:
    con = _con()
    ids = {r["id"].lower(): r["id"] for r in con.execute("SELECT id FROM witness")}
    shelf = {}
    for r in con.execute("SELECT id, shelfmark FROM witness WHERE shelfmark IS NOT NULL"):
        shelf.setdefault(re.sub(r"\W+", "", fold(r["shelfmark"])), []).append(r["id"])
    sov = {r["id"]: dict(r) for r in con.execute("SELECT id, name, reign FROM sovereign")}
    return {"ids": ids, "shelf": shelf, "sov": sov}


def resolve_entities(question: str) -> dict:
    """Identifiants de témoins cités : connus, inconnus (forme d'identifiant absente de la mémoire)."""
    idx = _index()
    known, unknown = [], []
    for m in ID_TOKEN.finditer(question):
        tok = m.group(0).strip(".-_")
        wid = idx["ids"].get(tok.lower())
        if wid:                                        # identifiant connu, même sans chiffre (« CARO-CHPROV-VIII »)
            known.append(wid)
            continue
        if not re.search(r"\d", tok) or not re.search(r"[A-Za-z]", tok):
            continue                                   # « 1190-1191 », « Saint-Denis » : pas des identifiants
        if re.fullmatch(r"[A-Z0-9]+(?:-[A-Za-z0-9]+)+", tok) and sum(c.isupper() for c in tok) >= 1:
            unknown.append(tok)
    for m in SHELF_TOKEN.finditer(question):
        key = re.sub(r"\W+", "", fold(m.group(0)))
        for wid in idx["shelf"].get(key, []):
            known.append(wid)
    seen = set()
    known = [w for w in known if not (w in seen or seen.add(w))]
    return {"known": known, "unknown": [u for u in unknown if u.lower() not in idx["ids"]]}


def classify(question: str) -> list[str]:
    q = fold(question)
    q = re.sub(ID_TOKEN, " ", q)                       # « K-1-7-2 » ne doit pas évoquer un champ
    return [f for f, pat in INTENTS if re.search(pat, q)]


# foyer interrogatif : le mot interrogatif fixe le champ avant les mots du reste de la phrase
# (« à quelle date l'acte conservé sous l'identifiant … » → date, pas tradition)
FOCUS = [
    ("date_text", r"^\W*(?:a quelle date|de quand|quand\b|en quelle annee|de quelle annee|quelle date)"),
    ("place", r"^\W*(?:ou\b|d.ou\b|en quel lieu|dans quel lieu|quel est le lieu)"),
    ("beneficiary", r"^\W*(?:en faveur de qui|au profit de qui|pour qui|a qui)"),
    ("sovereign", r"^\W*(?:quel roi|quel souverain|quelle reine|quel empereur|au nom de quel|sous quel regne)"),
    ("shelfmark", r"^\W*(?:sous quelle cote|quelle (?:est la )?cote)"),
]


def pick_field(question: str) -> str | None:
    """Un seul champ. D'abord le foyer interrogatif ; sinon l'indice le plus spécifique (ordre
    d'INTENTS) quand plusieurs se recouvrent par des mots génériques (« date » dans « quelle est la
    date du sceau » → sceau)."""
    hits = classify(question)
    q = fold(question)
    # « où et quand » : deux champs réellement demandés → non pris en charge (une réponse par champ)
    if re.search(r"\bou et quand\b|\bquand et ou\b|\bet (?:le|la) (?:lieu|date|cote|support)\b", q):
        return None
    for f, pat in FOCUS:
        if re.search(pat, q):
            return f
    return hits[0] if hits else None


def _premise(question: str, field: str, w: sqlite3.Row, sov_name: str | None) -> dict | None:
    """Valeur affirmée par la question et contredite par la notice (prémisse fausse)."""
    q = fold(re.sub(ID_TOKEN, " ", question))         # l'année « 520 » de « AD02-H-520 » n'est pas une prémisse
    if field == "support" or re.search(r"\becrit sur\b|\bsur (?:du |un )?(?:parchemin|papyrus|papier)\b", q):
        for term in SUPPORT_TERMS:
            if re.search(rf"\b(?:sur|en)\s+(?:du\s+|un\s+)?{term}\b", q) and w["support"]:
                if term not in fold(w["support"]):
                    return {"asserted": term, "field": "support", "notice": w["support"]}
    yrs = [int(y) for y in re.findall(r"\b(\d{3,4})\b", q) if 400 <= int(y) <= 1500]
    if yrs and w["year"]:
        y = yrs[0]
        if re.search(rf"\b(?:en|de|du|dat\w*\s+de)\s+{y}\b", q) and abs(int(w["year"]) - y) > 1:
            return {"asserted": str(y), "field": "date_text", "notice": w["date_text"]}
    if sov_name:
        idx = _index()
        for s in idx["sov"].values():
            n = fold(s["name"] or "")
            if len(n) > 4 and re.search(rf"\b{re.escape(n)}\b", q) and n != fold(sov_name):
                return {"asserted": s["name"], "field": "sovereign", "notice": sov_name}
    return None


def answer(question: str, verify: bool = True) -> dict:
    from karolin.epistemic.verifier import Verifier
    ent = resolve_entities(question)
    if ent["unknown"] and not ent["known"]:
        return {"status": "entite_inconnue", "answer": f"Aucun témoin « {ent['unknown'][0]} » dans la mémoire Karolin : "
                f"je n'affirme rien à son sujet.", "claims": [], "entities": ent}
    if len(ent["known"]) != 1:
        return {"status": "question_non_prise_en_charge", "answer": None, "claims": [], "entities": ent,
                "reason": "aucun témoin identifié" if not ent["known"] else "plusieurs témoins : une question par témoin",
                "route": "karolin.api.search_fulltext / karolin.engine.dossier"}
    wid = ent["known"][0]
    con = _con()
    w = con.execute("SELECT * FROM witness WHERE id=?", (wid,)).fetchone()
    sov = _index()["sov"].get(w["sovereign_id"]) if w["sovereign_id"] else None
    sov_name = sov["name"] if sov else None
    field = pick_field(question)
    prem = _premise(question, field or "", w, sov_name)
    if field is None and prem:
        field = prem["field"]                        # « pourquoi … établi par Louis IX ? » : la prémisse fixe le champ
    if field is None:
        return {"status": "question_non_prise_en_charge", "answer": None, "claims": [], "entities": ent,
                "reason": "champ demandé non reconnu ou multiple", "fields_detected": classify(question),
                "route": "karolin.api.get_witness (dossier intégral du témoin)"}
    value = sov_name if field == "sovereign" else (str(w[field]).strip() if w[field] is not None else "")
    out = {"witness_id": wid, "field": field, "entities": ent}
    if not value:
        out |= {"status": "abstention", "answer": ABSTAIN, "claims": [],
                "reason": f"champ « {FIELD_LABEL[field]} » vide dans la notice {w['provenance']}"}
        if prem:
            out["premise"] = prem
        return out
    ref_type, ref_id = ("sovereign", w["sovereign_id"]) if field == "sovereign" else ("witness", wid)
    prop = {"id": f"q:{wid}:{field}", "statement": f"{FIELD_LABEL[field].capitalize()} du témoin {wid} : {value}",
            "kind": "information_editoriale", "subject_type": "witness", "subject_id": wid, "predicate": field,
            "value": value,
            "evidence": [{"ref_type": ref_type, "ref_id": ref_id, "quote": value, "stance": "soutient"}]}
    if field == "sovereign":                       # le rattachement du témoin au souverain vient de la notice
        prop["evidence"].append({"ref_type": "witness", "ref_id": wid, "quote": f'"k": "{w["sovereign_id"]}"',
                                 "stance": "soutient", "independence_group": f"witness:{wid}"})
    verdict = Verifier(str(DB)).verify(prop).to_dict() if verify else None
    if verify and not verdict["may_be_presented_as_validated"]:
        out |= {"status": "abstention", "answer": "Je ne peux pas l'affirmer : la vérification de la source a échoué.",
                "claims": [], "verdict": verdict}
        return out
    text = value
    if prem:
        text = (f"La question suppose « {prem['asserted']} », mais la notice Karolin indique : "
                f"{FIELD_LABEL[prem['field']]} = {prem['notice']}. ") + (
                f"{FIELD_LABEL[field].capitalize()} : {value}." if prem["field"] != field else "")
        text = text.strip()
    out |= {"status": "premisse_corrigee" if prem else "repondu", "answer": text,
            "claims": [{"statement": prop["statement"], "source": w["provenance"], "evidence": prop["evidence"],
                        "verdict": verdict}],
            **({"premise": prem} if prem else {})}
    return out


def gate_text(sentences: list[str], validated_statements: list[str]) -> list[str]:
    """Barrière pour un texte rédigé par un modèle de langue : seules passent les phrases qui
    reprennent une proposition validée (comparaison normalisée) ; les autres sont retirées."""
    ok = {re.sub(r"\W+", " ", fold(s)).strip() for s in validated_statements}
    return [s for s in sentences if re.sub(r"\W+", " ", fold(s)).strip() in ok]


def main(argv=None):
    q = " ".join(argv if argv is not None else sys.argv[1:])
    print(json.dumps(answer(q), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
