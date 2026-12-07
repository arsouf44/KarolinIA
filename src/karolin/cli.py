"""CLI de KAROLIN UNIVERSALIS.

Exemples :
  karolin search "monogramme" --sovereign robert2
  karolin dossier K-1-7-1
  karolin literature --sovereign thierry3
  karolin seals --sovereign louis7
  karolin chronology --sovereign charles2 --originals
  karolin stats --group-by sovereign_id --field seal_status
  karolin counter seal_status conserve --sovereign louis7
  echo '{…}' | karolin verify
  karolin similar K-2-13/sceau --model dinov3L
  karolin coverage
"""
from __future__ import annotations

import argparse
import json
import sys

from karolin import api


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="karolin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("search"); s.add_argument("query", nargs="?"); s.add_argument("--sovereign")
    s.add_argument("--from", dest="year_from", type=int); s.add_argument("--to", dest="year_to", type=int)
    s.add_argument("--tradition"); s.add_argument("--seal"); s.add_argument("--type"); s.add_argument("--limit", type=int, default=50)
    s.add_argument("--all", action="store_true")
    d = sp.add_parser("dossier"); d.add_argument("witness_id")
    l = sp.add_parser("literature"); l.add_argument("query", nargs="?"); l.add_argument("--sovereign"); l.add_argument("--all", action="store_true")
    ft = sp.add_parser("fulltext"); ft.add_argument("query"); ft.add_argument("--publication"); ft.add_argument("--sovereign"); ft.add_argument("--all", action="store_true")
    ea = sp.add_parser("acts"); ea.add_argument("query", nargs="?"); ea.add_argument("--publication"); ea.add_argument("--linked", action="store_true"); ea.add_argument("--all", action="store_true")
    eg = sp.add_parser("act"); eg.add_argument("act_id")
    aq = sp.add_parser("ask"); aq.add_argument("question", nargs="+")
    hr = sp.add_parser("htr"); hr.add_argument("image"); hr.add_argument("--line", action="store_true")
    se = sp.add_parser("seals"); se.add_argument("--sovereign"); se.add_argument("--query")
    c = sp.add_parser("chronology"); c.add_argument("--sovereign"); c.add_argument("--query"); c.add_argument("--originals", action="store_true")
    st = sp.add_parser("stats"); st.add_argument("--group-by", default="sovereign_id"); st.add_argument("--field", default="seal_status")
    st.add_argument("--all-traditions", action="store_true")
    ce = sp.add_parser("counter"); ce.add_argument("field"); ce.add_argument("value"); ce.add_argument("--sovereign")
    sp.add_parser("verify")
    si = sp.add_parser("similar"); si.add_argument("image_id"); si.add_argument("--model", default="default"); si.add_argument("-k", type=int, default=20)
    sp.add_parser("coverage")
    a = ap.parse_args(argv)
    if a.cmd == "search":
        _print(api.search_witnesses(a.query, a.sovereign, a.year_from, a.year_to, a.tradition, a.seal, a.type,
                                    None, a.limit, a.all))
    elif a.cmd == "dossier":
        _print(api.get_witness(a.witness_id))
    elif a.cmd == "literature":
        _print(api.search_literature(a.query, a.sovereign, None, 50, a.all))
    elif a.cmd == "fulltext":
        _print(api.search_fulltext(a.query, a.publication, a.sovereign, exhaustive=a.all))
    elif a.cmd == "acts":
        _print(api.search_edition_acts(a.query, a.publication, a.linked, exhaustive=a.all))
    elif a.cmd == "act":
        _print(api.get_edition_act(a.act_id))
    elif a.cmd == "ask":
        _print(api.answer_question(" ".join(a.question)))
    elif a.cmd == "htr":
        _print(api.read_handwriting(a.image, a.line))
    elif a.cmd == "seals":
        _print(api.seal_types(a.sovereign, a.query))
    elif a.cmd == "chronology":
        _print(api.chronology(a.sovereign, a.query, a.originals))
    elif a.cmd == "stats":
        _print(api.statistics(a.group_by, a.field, not a.all_traditions))
    elif a.cmd == "counter":
        _print(api.find_counterexamples(a.field, a.value, a.sovereign))
    elif a.cmd == "verify":
        _print(api.verify_proposition(json.load(sys.stdin)))
    elif a.cmd == "similar":
        _print(api.similar_images(a.image_id, a.model, a.k))
    elif a.cmd == "coverage":
        _print(api.coverage())


if __name__ == "__main__":
    main()
