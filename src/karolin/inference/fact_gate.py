"""Barrière universelle (jeu v3) : aucune erreur PORTEUSE ne sort ; les détails accessoires sont signalés.

Règle du commanditaire (2026-12-09) : « Mieux vaut des abstentions que des erreurs […] il est interdit de faire
de grosses erreurs ou qui peuvent directement affecter la réponse et la rendre complètement fausse. Une erreur
qui ne coûte rien à la réponse et qui est petite passe, mais pas les grosses. »

Deux niveaux :
  - affirmation PORTEUSE (la réponse en dépend : valeur d'un champ, témoin, numéro de type, légende lue,
    publication citée, nom de chancellerie, millésime, nombre d'éléments annoncé) : recalculée dans la mémoire
    exacte (`knowledge/karolin.db`) à partir des SEULS identifiants de la question ; si elle diffère, la réponse
    est rejetée et remplacée par une abstention motivée (ou par la réponse de la mémoire exacte, déclarée comme
    telle, si `fallback=True`) ;
  - détail ACCESSOIRE (numéro de page, nombre d'actes d'un notaire, exemple d'acte) : la réponse passe, mais le
    détail est consigné dans `signalements` pour que le lecteur (Claude Opus) le contrôle dans la littérature.

La barrière n'utilise jamais la réponse attendue d'un jeu d'évaluation : seulement les identifiants (témoin,
champ, type de sceau, souverain, acte) qu'une question porte, et la preuve montrée au modèle.

Décisions : `verifie` (toutes les porteuses vérifiées), `abstention` (le modèle ne sait pas, ou refuse une
implication), `rejete` (au moins une porteuse fausse ou invérifiable : rien ne sort du modèle).
"""
from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache

from karolin.training.sft_v3 import DB, SEAL_STATUS, atlas_sets, chancery_seen, fold, seal_ref, tool_signatures

DONT_KNOW_PREFIX = "je ne le sais pas"
ABSTAIN_FORMS = ("je ne le sais pas", "la notice karolin ne l'indique pas", "la preuve fournie ne l'indique pas",
                 "les passages fournis n'en parlent pas", "aucun des passages fournis ne contient ce texte")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", fold(s or "")).strip().rstrip(".").strip()


def is_abstention(raw: str) -> bool:
    t = norm(raw)
    return any(t.startswith(a) for a in ABSTAIN_FORMS)


def _con():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


@lru_cache(maxsize=1)
def _sov_names() -> dict:
    with _con() as con:
        return {r[0]: r[1] for r in con.execute("SELECT id, name FROM sovereign")}


@lru_cache(maxsize=1)
def _atlas():
    with _con() as con:
        names, legs, monos = atlas_sets(con)
        from karolin.training.sft_v3 import phrase_monogram_refs
        full_monos = {}
        for sid, nm in names.items():
            full_monos[sid] = list(monos.get(sid, [])) or phrase_monogram_refs(con, sid, nm, names)
        return {k: list(v) for k, v in legs.items()}, full_monos


@lru_cache(maxsize=1)
def _chancery():
    with _con() as con:
        _, resolved, seen = chancery_seen(con)
        return resolved, {s: {f: list(ids) for f, ids in d.items()} for s, d in seen.items()}


def _out(decision: str, porteuses: list, signalements: list | None = None, reason: str = "", fallback: str | None = None,
         answer: str | None = None) -> dict:
    d = {"decision": decision, "porteuses": porteuses, "signalements": signalements or []}
    if reason:
        d["reason"] = reason
    if answer is not None:
        d["answer"] = answer
    if fallback:
        d["reponse_memoire"] = fallback
    return d


def _strip_ref(raw: str, marker: str) -> tuple[str, str | None]:
    """Sépare « valeur (marker …) » en (valeur, intérieur de la parenthèse finale) ; sans renvoi : (texte, None)."""
    t = re.sub(r"\s+", " ", raw.strip()).rstrip(".")
    i = t.rfind(f" ({marker}")
    if i < 0 or not t.endswith(")"):
        return t, None
    return t[:i].strip(), t[i + 2:-1]


def _unquote(v: str) -> str:
    v = v.strip()
    m = re.fullmatch(r"«\s*(.+?)\s*»", v)
    return m.group(1) if m else v


# ------------------------------------------------------------------ témoin : un champ de notice, de mémoire
def check_witness_field(raw: str, wid: str, field: str) -> dict:
    with _con() as con:
        w = con.execute("SELECT * FROM witness WHERE id=?", (wid,)).fetchone()
    if w is None:
        return _out("rejete", [], reason=f"témoin {wid} inconnu de la mémoire exacte")
    w = dict(w)
    truth = (_sov_names().get(w["sovereign_id"]) or "") if field == "sovereign" else (str(w.get(field) or "").strip())
    shown = SEAL_STATUS.get(truth, truth) if field == "seal_status" else truth
    fb = f"{shown} (notice Karolin {wid})" if shown else None
    if is_abstention(raw):
        return _out("abstention", [], fallback=fb)
    val, ref = _strip_ref(raw, "notice Karolin")
    p = [{"quoi": f"{field} du témoin {wid}", "dit": val, "memoire": shown or None}]
    if ref is not None and norm(ref.replace("notice Karolin", "")) != norm(wid):
        return _out("rejete", p, reason=f"renvoi à une autre notice ({ref})", fallback=fb)
    if not shown:
        return _out("rejete", p, reason="la notice ne porte pas ce champ : seule une abstention est juste", fallback=fb)
    if norm(_unquote(val)) != norm(shown):
        return _out("rejete", p, reason="valeur différente de la notice", fallback=fb)
    return _out("verifie", p, answer=raw.strip())


# ------------------------------------------------------------------ type de sceau (Douët d'Arcq)
def check_seal_field(raw: str, type_id: str, field: str) -> dict:
    with _con() as con:
        t = con.execute("SELECT * FROM seal_type WHERE id=?", (type_id,)).fetchone()
    if t is None:
        return _out("rejete", [], reason=f"type de sceau {type_id} inconnu")
    t = dict(t)
    truth = (t.get(field) or "").strip()
    fb = ((f"« {truth} » ({seal_ref(t)})" if field == "legend" and not truth.startswith("(") else f"{truth} ({seal_ref(t)})")
          if truth else None)
    if is_abstention(raw):
        return _out("abstention", [], fallback=fb)
    val, ref = _strip_ref(raw, "Douët d'Arcq")
    p = [{"quoi": f"{field} du type Douët d'Arcq n° {t['num']}", "dit": val, "memoire": truth or None}]
    sig = []
    if ref is not None:
        m = re.match(r"Douët d'Arcq, n° (?P<n>[^,]+)(?:, p\. (?P<p>.+))?$", ref)
        if not m or norm(m["n"]) != norm(str(t["num"])):
            return _out("rejete", p, reason=f"renvoi à un autre numéro de Douët d'Arcq ({ref})", fallback=fb)
        if (m["p"] or "") and t.get("page") and norm(m["p"]) != norm(str(t["page"])):
            sig.append(f"page {m['p']} donnée pour Douët d'Arcq n° {t['num']} (mémoire : p. {t['page']}) — accessoire")
    if not truth:
        return _out("rejete", p, reason="Douët d'Arcq ne donne pas ce renseignement : seule une abstention est juste")
    if norm(_unquote(val)) != norm(truth):
        return _out("rejete", p, reason="valeur différente de l'inventaire", fallback=fb)
    return _out("verifie", p, sig, answer=raw.strip())


# ------------------------------------------------------------------ listes : sceaux / témoins d'un souverain
COUNT = re.compile(r"^(?P<k>\d+) (?:types?|témoins?)\b")


def _list_parts(raw: str, head_sep: str = " — ", tail: str = "") -> tuple[int | None, list[str], bool]:
    t = re.sub(r"\s+", " ", raw.strip())
    k = None
    m = COUNT.match(t)
    if m:
        k = int(m["k"])
        t = t[t.find(head_sep) + len(head_sep):] if head_sep in t else t[t.find(":") + 1:]
    if tail and t.rstrip(".").endswith(tail):
        t = t.rstrip(".")[:-len(tail)]
    t = t.strip().rstrip(".")
    parts = [x.strip() for x in t.split(" ; ") if x.strip()]
    more = bool(parts) and parts[-1] == "…"
    return k, [x for x in parts if x != "…"], more


def check_sovereign_seals(raw: str, sid: str) -> dict:
    name = _sov_names().get(sid)
    with _con() as con:
        ts = [dict(r) for r in con.execute("SELECT * FROM seal_type WHERE sovereign_id=? ORDER BY CAST(num AS INTEGER)",
                                           (sid,))]
    if is_abstention(raw):
        return _out("abstention", [], fallback=None if not ts else f"{len(ts)} type(s) chez Douët d'Arcq (mémoire exacte)")
    if not ts:
        return _out("rejete", [{"quoi": f"sceaux de {name}", "dit": raw.strip(), "memoire": None}],
                    reason="aucun type de sceau de ce souverain dans l'inventaire : seule une abstention est juste")
    by_num = {str(t["num"]): t for t in ts}
    k, parts, _ = _list_parts(raw)
    porteuses = []
    if k is not None and k != len(ts):
        return _out("rejete", [{"quoi": "nombre de types", "dit": k, "memoire": len(ts)}],
                    reason="nombre de types annoncé différent de l'inventaire")
    if not parts:
        return _out("rejete", [], reason="aucun type de sceau énoncé sous une forme vérifiable")
    for part in parts:
        m = re.match(r"^n° (?P<n>\S+) \((?P<who>.*?)\) : (?P<leg>.+)$", part)
        if not m or m["n"] not in by_num:
            return _out("rejete", [{"quoi": "type cité", "dit": part, "memoire": sorted(by_num)}],
                        reason="type de sceau absent de l'inventaire de ce souverain ou forme non vérifiable")
        t = by_num[m["n"]]
        leg = (t["legend"] or "").strip()
        said = _unquote(m["leg"])
        ok_leg = norm(said) == norm(leg) if leg else norm(said) in ("legende non donnee", "")
        ok_years = norm(str(t["years"] or "")) in norm(m["who"]) if t["years"] else True
        porteuses.append({"quoi": f"légende et années du n° {m['n']}", "dit": part,
                          "memoire": f"{t['years']} : {leg}"})
        if not ok_leg or not ok_years:
            return _out("rejete", porteuses, reason=f"légende ou années du n° {m['n']} différentes de l'inventaire")
    return _out("verifie", porteuses, answer=raw.strip())


def check_sovereign_witnesses(raw: str, sid: str, aspect: str) -> dict:
    name = _sov_names().get(sid)
    with _con() as con:
        ws = con.execute("SELECT id, shelfmark, seal_status, monogram FROM witness WHERE sovereign_id=? ORDER BY id",
                         (sid,)).fetchall()
        best = con.execute("SELECT best_seal_witness FROM sovereign WHERE id=?", (sid,)).fetchone()
    if aspect == "meilleur":
        b = best[0] if best else None
        if is_abstention(raw):
            return _out("abstention", [], fallback=b)
        ids = re.findall(r"[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+", raw)
        p = [{"quoi": f"témoin de référence du sceau de {name}", "dit": ids[:1], "memoire": b}]
        if not b or not ids or ids[0] != b:
            return _out("rejete", p, reason="témoin de référence différent de la fiche Karolin", fallback=b)
        return _out("verifie", p, answer=raw.strip())
    items = {w[0]: w for w in ws if (w[2] in ("conserve", "fragment") if aspect == "sceau" else w[3])}
    if is_abstention(raw):
        return _out("abstention", [], fallback=None if not items else f"{len(items)} témoin(s) (mémoire exacte)")
    if not items:
        return _out("rejete", [{"quoi": f"témoins de {name} ({aspect})", "dit": raw.strip(), "memoire": []}],
                    reason="aucun témoin de ce souverain ne répond au critère : seule une abstention est juste")
    k, parts, _ = _list_parts(raw, head_sep=" : ", tail=" (notices Karolin)")
    if k is not None and k != len(items):
        return _out("rejete", [{"quoi": "nombre de témoins", "dit": k, "memoire": len(items)}],
                    reason="nombre de témoins annoncé différent des notices")
    if not parts:
        return _out("rejete", [], reason="aucun témoin énoncé sous une forme vérifiable")
    porteuses = []
    for part in parts:
        m = re.match(r"^(?P<id>\S+) \((?P<v>.+)\)$", part)
        wid = m["id"] if m else part
        porteuses.append({"quoi": "témoin cité", "dit": part})
        if wid not in items:
            return _out("rejete", porteuses, reason=f"{wid} ne figure pas parmi les témoins de {name} répondant au critère")
        w = items[wid]
        truth = SEAL_STATUS.get(w[2], w[2]) if aspect == "sceau" else (w[3] or "")
        if m and norm(m["v"]) != norm(truth):
            return _out("rejete", porteuses, reason=f"état ou monogramme de {wid} différent de la notice")
    return _out("verifie", porteuses, answer=raw.strip())


# ------------------------------------------------------------------ littérature lue : légendes et monogrammes
def _split_ref(ref: str) -> tuple[str, str | None]:
    m = re.match(r"^(?P<r>.+), p\. (?P<p>[^,]+?)\.?$", ref.strip())
    return (m["r"], m["p"]) if m else (ref.strip(), None)


def check_legends(raw: str, sid: str) -> dict:
    legs, _ = _atlas()
    L = legs.get(sid, [])
    if is_abstention(raw):
        return _out("abstention", [], fallback=None if not L else "lectures attestées dans la mémoire exacte")
    t = re.sub(r"\s*—\s*lectures rapportées, non vérifiées sur l'original\.?$", "", raw.strip())
    parts = [x.strip() for x in t.split(" ; ") if x.strip()]
    attested = {}
    for _, run, ref, _ in L:                    # (lecture, publication) → pages attestées
        r0, p0 = _split_ref(ref)
        attested.setdefault((norm(run), norm(r0)), set()).add(norm(p0 or ""))
    readings = {norm(run) for _, run, _, _ in L}
    porteuses, sig = [], []
    if not parts:
        return _out("rejete", [], reason="aucune lecture énoncée")
    for part in parts:
        m = re.match(r"^« (?P<run>.+?) » \((?P<ref>.+)\)$", part)
        porteuses.append({"quoi": "lecture de légende et sa source", "dit": part})
        if not m:
            return _out("rejete", porteuses, reason="lecture sans source vérifiable")
        r, pg = _split_ref(m["ref"])
        if norm(m["run"]) not in readings:
            return _out("rejete", porteuses, reason="lecture de légende non attestée dans la littérature lue pour ce souverain")
        hit = attested.get((norm(m["run"]), norm(r)))
        if hit is None:
            return _out("rejete", porteuses, reason="lecture attribuée à une publication qui ne la donne pas")
        known = sorted(x for x in hit if x)
        if pg and known and norm(pg) not in known:
            sig.append(f"page {pg} pour « {m['run']} » (mémoire : p. {', '.join(known)}) — accessoire")
    return _out("verifie", porteuses, sig, answer=raw.strip())


def check_monograms(raw: str, sid: str) -> dict:
    _, monos = _atlas()
    M = monos.get(sid, [])
    if is_abstention(raw):
        return _out("abstention", [], fallback=None if not M else "références attestées dans la mémoire exacte")
    refs = {}
    for _, ref, _ in M:                         # une même publication peut être attestée à plusieurs pages
        r0, p0 = _split_ref(ref)
        refs.setdefault(norm(r0), set()).add(norm(p0 or ""))
    parts = [x.strip() for x in raw.strip().rstrip(".").split(" ; ") if x.strip()]
    porteuses, sig = [], []
    if not parts:
        return _out("rejete", [], reason="aucune référence énoncée")
    for part in parts:
        r, pg = _split_ref(part)
        porteuses.append({"quoi": "étude citée sur le monogramme", "dit": part})
        if norm(r) not in refs:
            return _out("rejete", porteuses, reason="publication non attestée pour le monogramme de ce souverain")
        known = sorted(x for x in refs[norm(r)] if x)
        if pg and known and norm(pg) not in known:
            sig.append(f"page {pg} pour {r} (mémoire : p. {', '.join(known)}) — accessoire")
    return _out("verifie", porteuses, sig, answer=raw.strip())


# ------------------------------------------------------------------ chancellerie (recognitions des éditions)
def check_chancery(raw: str, sid: str, min_acts: int = 2) -> dict:
    resolved, seen = _chancery()
    people = {f: ids for f, ids in seen.get(sid, {}).items() if len(ids) >= min_acts}
    if is_abstention(raw):
        return _out("abstention", [], fallback=None if not people else "noms lus dans la mémoire exacte")
    if not people:
        return _out("rejete", [{"quoi": "noms de chancellerie", "dit": raw.strip(), "memoire": []}],
                    reason=f"aucun nom lu au moins {min_acts} fois : seule une abstention est juste")
    t = re.sub(r"\s*—\s*formes lues dans les recognitions des éditions \(OCR non corrigé\)\.?$", "", raw.strip())
    parts = [x.strip() for x in t.split(" ; ") if x.strip()]
    porteuses, sig = [], []
    if not parts:
        return _out("rejete", [], reason="aucun nom énoncé")
    for part in parts:
        m = re.match(r"^(?P<f>\S+)(?: \((?P<k>\d+) actes?(?:, ex\. (?P<ex>\S+?))?\))?$", part)
        porteuses.append({"quoi": "membre de la chancellerie", "dit": part})
        if not m or m["f"] not in people:
            return _out("rejete", porteuses, reason="nom non lu dans les recognitions des actes de ce souverain")
        ids = people[m["f"]]
        if m["k"] and int(m["k"]) != len(ids):
            sig.append(f"{m['f']} : {m['k']} actes annoncés (mémoire : {len(ids)}) — accessoire")
        if m["ex"] and m["ex"] not in ids:
            sig.append(f"{m['f']} : exemple {m['ex']} non retrouvé parmi ses actes — accessoire")
    return _out("verifie", porteuses, sig, answer=raw.strip())


# ------------------------------------------------------------------ millésime de l'Incarnation
def check_incarnation(raw: str, act_id: str) -> dict:
    from karolin.knowledge.patterns import year_and_source
    with _con() as con:
        r = con.execute("SELECT dating, header FROM edition_act WHERE id=?", (act_id,)).fetchone()
    if r is None:
        return _out("rejete", [], reason=f"acte {act_id} inconnu")
    y, src = year_and_source(r[0], r[1])
    truth = y if src == "incarnation" else None
    if is_abstention(raw):
        return _out("abstention", [], fallback=str(truth) if truth else None)
    m = re.fullmatch(r"\s*(\d{3,4})\s*\.?\s*", raw or "")
    p = [{"quoi": f"millésime de l'Incarnation de {act_id}", "dit": raw.strip(), "memoire": truth}]
    if not m:
        return _out("rejete", p, reason="millésime non donné en chiffres")
    if truth is None:
        return _out("rejete", p, reason="la clause ne porte pas de millésime de l'Incarnation lisible : seule une abstention est juste")
    if int(m.group(1)) != truth:
        return _out("rejete", p, reason="millésime différent de la lecture de la clause", fallback=str(truth))
    return _out("verifie", p, answer=raw.strip())


# ------------------------------------------------------------------ implication citation → énoncé
FIELD_BY_LABEL = {"Date": "date_text", "Lieu": "place", "Type diplomatique": "act_type_label", "Tradition": "tradition",
                  "Support": "support", "Sceau": "seal_status", "Cote": "shelfmark", "Bénéficiaire": "beneficiary",
                  "Souverain": "sovereign"}
STRUCT = re.compile(r"^(?P<lab>" + "|".join(map(re.escape, FIELD_BY_LABEL)) + r") du témoin (?P<id>\S+) : (?P<v>.+)$")


def _parse_ev(prompt: str) -> list[dict]:
    ev = prompt.split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0] if "Preuve :\n" in prompt else ""
    out = []
    for m in re.finditer(r"Citation : « (?P<q>.*?) »\nSource : (?P<s>.+)", ev, re.S):
        s = m["s"].strip()
        mw = re.match(r"notice Karolin du témoin (\S+)", s)
        ms = re.match(r"fiche Karolin du souverain (\S+)", s)
        if mw:
            out.append({"ref_type": "witness", "ref_id": mw.group(1), "quote": m["q"], "stance": "soutient"})
        elif ms:
            out.append({"ref_type": "sovereign", "ref_id": ms.group(1), "quote": m["q"], "stance": "soutient"})
        else:
            out.append({"ref_type": "publication", "ref_id": None, "label": s, "quote": m["q"], "stance": "soutient"})
    return out


@lru_cache(maxsize=1)
def _verifier():
    from karolin.epistemic.verifier import Verifier
    return Verifier(str(DB))


def check_implication(raw: str, statement: str, prompt: str, publications: list | None = None) -> dict:
    t = norm(raw)
    if t.startswith("n'implique pas"):
        return _out("abstention", [], reason="le modèle n'établit rien (refus d'implication)")
    if t != "implique":
        return _out("rejete", [], reason="réponse ni IMPLIQUE ni N'IMPLIQUE PAS")
    sup = _parse_ev(prompt)
    for e in sup:
        if e["ref_type"] == "publication" and publications:
            e["ref_id"] = publications[0]
    st = re.sub(r"\s+", " ", statement).strip()
    prop = {"id": "gate:impl", "statement": st, "kind": "information_editoriale", "evidence": sup}
    m = STRUCT.match(st)
    if m:
        prop.update({"subject_type": "witness", "subject_id": m["id"], "predicate": FIELD_BY_LABEL[m["lab"]],
                     "value": m["v"]})
    v = _verifier()
    chk = v.check_binding(prop, sup)
    p = [{"quoi": "la preuve établit l'énoncé", "dit": st, "controle_V7": chk.detail}]
    if not chk.ok:
        return _out("rejete", p, reason=f"le contrôle déterministe V7 ne confirme pas l'implication : {chk.detail}")
    return _out("verifie", p, answer="IMPLIQUE")


# ------------------------------------------------------------------ plan d'appels d'outils
def check_plan(raw: str) -> dict:
    try:
        plan = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return _out("rejete", [], reason="plan non JSON")
    sig = tool_signatures()
    sovs = _sov_names()
    if not isinstance(plan, list) or not plan:
        return _out("rejete", [], reason="plan vide ou non liste")
    for step in plan:
        if not isinstance(step, dict) or step.get("outil") not in sig:
            return _out("rejete", [{"quoi": "outil", "dit": step}], reason="outil inexistant")
        args = step.get("arguments") or {}
        if not isinstance(args, dict) or any(k not in sig[step["outil"]] for k in args):
            return _out("rejete", [{"quoi": "arguments", "dit": step}], reason="argument inconnu de l'outil")
        for k in ("sovereign", "emetteur"):
            if k in args and args[k] not in sovs:
                return _out("rejete", [{"quoi": "souverain", "dit": args[k]}], reason="identifiant de souverain inconnu")
    return _out("verifie", [{"quoi": "plan exécutable", "dit": len(plan)}], answer=raw.strip())


# ------------------------------------------------------------------ répartition par forme (jeu v3)
def gate_item(item: dict, raw: str) -> dict:
    """Applique la barrière à une question du jeu v3 en n'utilisant que ses identifiants (jamais `answer`)."""
    k = item["kind"]
    f = item.get("fact") or {}
    if k in ("lecture", "absent", "autre_temoin", "premisse") or k.endswith("_litt"):
        from karolin.inference.reader import gate as gate_notice
        from karolin.inference.reader import gate_literature
        from karolin.training.audit import parse_passages
        ev = item["prompt"].split("Preuve :\n", 1)[1].split("\n\nQuestion :", 1)[0]
        if k.endswith("_litt"):
            ps = parse_passages(ev)
            g = gate_literature(raw, [ps[x] for x in sorted(ps)])
        else:
            g = gate_notice(raw, item["witness_id"], ev, item.get("field"))
        dec = {"lecture": "verifie", "premisse_corrigee": "verifie", "citation_verifiee": "verifie",
               "renvoi_verifie": "verifie", "refus_autre_temoin": "abstention", "abstention": "abstention"}.get(g["decision"],
                                                                                                                   "rejete")
        return {"decision": dec, "porteuses": [g], "signalements": [], **({"reason": g.get("reason")} if dec == "rejete" else {})}
    if k == "temoin_par_coeur":
        return check_witness_field(raw, f["id"], f["field"])
    if k == "sceau_type":
        return check_seal_field(raw, f["id"], f["field"])
    if k == "sceaux_souverain":
        return check_sovereign_seals(raw, f["sovereign_id"])
    if k == "temoins_souverain":
        if f.get("field") == "best_seal_witness":
            return check_sovereign_witnesses(raw, f["id"], "meilleur")
        return check_sovereign_witnesses(raw, f["sovereign_id"], f["aspect"])
    if k == "legende_litterature":
        return check_legends(raw, f["sovereign_id"])
    if k == "monogramme_litterature":
        return check_monograms(raw, f["sovereign_id"])
    if k == "chancellerie":
        return check_chancery(raw, f["sovereign_id"], int(f.get("min_acts", 2)))
    if k == "date_incarnation":
        return check_incarnation(raw, item["act_id"])
    if k == "implication":
        return check_implication(raw, item["statement"], item["prompt"], item.get("publications"))
    if k == "plan_outils":
        return check_plan(raw)
    return _out("rejete", [], reason=f"forme {k} sans contrôle : rien ne sort")
