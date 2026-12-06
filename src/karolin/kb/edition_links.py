"""Repérage des cotes des témoins Karolin dans la littérature acquise (tâche D8, étape 1).

Pour chaque témoin conservé aux Archives nationales dans une série à cotes univoques (K, J, L, S,
AE/II, P), on cherche la cote dans toutes les pages de littérature de la mémoire exacte, sous ses
graphies imprimées (« K 1, n° 5 », « K. 1, n° 5 », « K1, n" 5 », « K 1 n° 5 »). Le numéro est
borné : « n° 5 » ne trouve pas « n° 50 ». Chaque occurrence est consignée avec la page et une citation
exacte du contexte : c'est une **mention de la cote**, pas encore la preuve que la page édite l'acte
(une étude peut citer la cote). Le type de mention est qualifié quand la page le dit sans ambiguïté :
« Original » ou « Orig. » dans les 120 caractères qui précèdent → `tradition_originale_citée`.
Sous-numéros : « n° 12/1 » ne désigne que le témoin 12/1 ; « n° 12 » sans sous-numéro, quand seuls
des témoins 12/x existent, est rattaché à chacun avec `ambiguous: true`.

Les témoins d'autres dépôts (cotes relatives à un fonds : « H 3, n° 2 ») ne sont pas cherchés :
leur cote seule ne les identifie pas.

Sortie : research/alignment/witness_cote_mentions.jsonl (versionné : identifiants, pages, citations
courtes) et un résumé sur la sortie standard.
Usage : python -m karolin.kb.edition_links [--db knowledge/karolin.db]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SERIES = r"(K|J|L|S|AE/II|P)"
SM = re.compile(r"^" + SERIES + r"\s*(\d+[A-Za-z]?)\s*,?\s*n[°o\"º]\s*(\d+)(?:\s*[/-]\s*(\d+))?\s*$")


# Une seule expression pour toutes les cotes imprimées ; la table (série, carton, numéro) → témoins
# fait le reste. « n° 5 » ne trouve pas « n° 50 » (numéro borné à droite).
ANY = re.compile(r"(?<![A-Za-z])(K|J|L|S|AE\s*/\s*II|P)\s*\.?\s*(\d+[A-Za-z]?)\s*[,.]?\s*n\s*[°o\"º'’]?\s*\.?\s*(\d+)(?!\d)"
                 r"(?:\s*/\s*(\d+)(?!\d))?")


def matches(m: re.Match, table: dict) -> list[tuple[tuple, bool]]:
    """Témoins désignés par une cote imprimée, avec le drapeau « ambigu ».
    Sous-numéro imprimé (« n° 12/1 ») : seul le témoin de même sous-numéro. Sans sous-numéro imprimé :
    le témoin sans sous-numéro ; à défaut, tous ceux du numéro, marqués ambigus (la page peut désigner
    le numéro entier ou avoir perdu le sous-numéro)."""
    key = (re.sub(r"\s+", "", m.group(1)), m.group(2), m.group(3))
    cands, sub = table.get(key, ()), m.group(4)
    if sub is not None:
        return [(w, False) for w in cands if w[5] == sub]
    exact = [w for w in cands if w[5] is None]
    if exact:
        return [(w, False) for w in exact]
    return [(w, True) for w in cands]


def witnesses(con: sqlite3.Connection):
    for wid, sm, dep, depf in con.execute("SELECT id, shelfmark, depository, depository_full FROM witness"):
        if dep and "Archives nationales" not in dep:
            continue
        m = SM.match((sm or "").strip())
        if m:
            yield wid, sm, m.group(1), m.group(2), m.group(3), m.group(4)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "knowledge" / "karolin.db"))
    ap.add_argument("--out", default=str(ROOT / "research" / "alignment" / "witness_cote_mentions.jsonl"))
    a = ap.parse_args(argv)
    con = sqlite3.connect(a.db)
    ws = list(witnesses(con))
    table = collections.defaultdict(list)
    for w in ws:
        table[(w[2], w[3], w[4])].append(w)
    titles = {pid: (t or "") for pid, t in con.execute("SELECT id, title FROM publication")}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_hits, per_w, per_pub = 0, collections.Counter(), collections.Counter()
    with out.open("w", encoding="utf-8") as f:
        for pid, page, label, text in con.execute("SELECT publication_id, page, label, text FROM literature_page"):
            for m in ANY.finditer(text):
                for w, ambiguous in matches(m, table):
                    before = text[max(0, m.start() - 120):m.start()]
                    ctx = re.sub(r"\s+", " ", text[max(0, m.start() - 160):m.end() + 160]).strip()
                    kind = "tradition_originale_citée" if re.search(r"\bOrig(?:inal|\.)", before) else "mention"
                    f.write(json.dumps({"witness_id": w[0], "shelfmark": w[1], "publication_id": pid,
                                        "publication_title": titles.get(pid, "")[:160], "page": page, "label": label,
                                        "match": m.group(0), "kind": kind, "ambiguous": ambiguous, "context": ctx}, ensure_ascii=False) + "\n")
                    n_hits += 1
                    per_w[w[0]] += 1
                    per_pub[pid] += 1
    print(json.dumps({"témoins_cherchés": len(ws), "témoins_trouvés": len(per_w), "occurrences": n_hits,
                      "publications": len(per_pub),
                      "principales_publications": [(p, titles.get(p, "")[:70], n) for p, n in per_pub.most_common(12)]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
