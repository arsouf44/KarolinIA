"""Éditions de sources primaires (actes royaux, formulaires, capitulaires, sceaux) et manuels
fondateurs, numérisés sur Internet Archive → mémoire exacte, volume par volume.

Le modèle doit connaître les actes eux-mêmes, pas seulement la littérature qui en parle : chaque
édition de la liste ci-dessous est cherchée sur Internet Archive (API advancedsearch), chaque
volume candidat est **contrôlé** (mots obligatoires du titre, auteur attendu s'il est donné, date
dans l'intervalle de l'édition) puis acquis par `ia_volumes.load_volume` (couche OCR paginée,
robots.txt respecté). Un candidat douteux est consigné comme rejeté avec la raison, jamais acquis.
Doublons (même titre, même tome) : un seul exemplaire, le premier qui a une couche OCR paginée.

Sortie : research/bibliography/coverage_editions.jsonl (pub_id `pub:iavol:<id>`, pages dans
data/literature/iavol/) ; research/bibliography/editions_candidates.jsonl (décisions motivées).
Usage : python -m karolin.sources.editions [--search] [--only clé,clé]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import urllib.parse

from karolin.sources.ia_volumes import fold, load_volume
from karolin.sources.internet_archive import rights_for
from karolin.sources.readonly_http import get_json

ROOT = Path(__file__).resolve().parents[3]
BIB = ROOT / "research" / "bibliography"

# clé, intitulé, requête IA, mots obligatoires (titre replié), auteur attendu (replié, facultatif), années
TARGETS = [
    ("mgh_dd_merov", "MGH, Diplomata regum Francorum e stirpe Merowingica (Pertz, 1872)",
     'title:(diplomata) AND (title:(merowingica) OR title:(merovingica))', ["diplomata"], None, (1872, 1872)),
    ("mgh_dd_kar1", "MGH, Diplomata Karolinorum I : Pippin, Karlmann, Karl der Grosse (Mühlbacher, 1906)",
     'title:(diplomata karolinorum) OR title:("urkunden der karolinger")', ["karolin"], None, (1906, 1906)),
    ("pardessus", "Pardessus, Diplomata, chartae, epistolae, leges aliaque instrumenta ad res Gallo-Francicas spectantia (1843-1849)",
     'creator:(pardessus) AND title:(diplomata)', ["diplomata"], "pardessus", (1843, 1849)),
    ("lauer_samaran", "Lauer et Samaran, Les diplômes originaux des Mérovingiens (1908)",
     'title:("diplomes originaux des merovingiens") OR title:("diplômes originaux des mérovingiens")', ["diplomes", "merovingiens"], None, (1908, 1908)),
    ("sickel_acta", "Sickel, Acta regum et imperatorum Karolinorum digesta et enarrata (1867)",
     'title:(acta regum imperatorum karolinorum) OR (creator:(sickel) AND title:(acta))', ["acta", "karolin"], None, (1867, 1867)),
    ("bm_regesta", "Böhmer–Mühlbacher, Die Regesten des Kaiserreichs unter den Karolingern (1880-1908)",
     'title:("regesten des kaiserreichs unter den karolingern")', ["regesten", "karolingern"], None, (1880, 1908)),
    ("zeumer_formulae", "MGH, Formulae Merowingici et Karolini aevi (Zeumer, 1882-1886)",
     'title:(formulae merowingici karolini)', ["formulae"], None, (1882, 1886)),
    ("capitularia", "MGH, Capitularia regum Francorum (Boretius et Krause, 1883-1897)",
     'title:(capitularia regum francorum)', ["capitularia"], None, (1881, 1897)),
    ("prou_philippe1", "Prou, Recueil des actes de Philippe Ier, roi de France (1908)",
     'title:("actes de philippe ier")', ["actes", "philippe"], None, (1908, 1908)),
    ("levillain_pepin", "Levillain, Recueil des actes de Pépin Ier et de Pépin II, rois d'Aquitaine (1926)",
     'title:("actes de pepin") OR title:("actes de pépin")', ["actes", "pepin"], None, (1926, 1926)),
    ("luchaire_louis7", "Luchaire, Études sur les actes de Louis VII (1885)",
     'title:("actes de louis vii")', ["actes", "louis"], None, (1885, 1885)),
    ("soehnee_henri1", "Soehnée, Catalogue des actes d'Henri Ier, roi de France (1907)",
     'title:("actes d\'henri ier") OR (creator:(soehnee) AND title:(catalogue))', ["actes", "henri"], None, (1907, 1907)),
    ("delisle_pa", "Delisle, Catalogue des actes de Philippe-Auguste (1856)",
     'title:("catalogue des actes de philippe")', ["catalogue", "philippe"], None, (1856, 1856)),
    ("teulet_layettes", "Teulet et al., Layettes du Trésor des chartes (1863-1909)",
     'title:("layettes du tresor des chartes") OR title:("layettes du trésor des chartes")', ["layettes"], None, (1863, 1909)),
    ("bouquet_rhf", "Bouquet et al., Recueil des historiens des Gaules et de la France (diplômes et chartes, éd. 1738-1904)",
     'title:("recueil des historiens des gaules")', ["historiens", "gaules"], None, (1738, 1904)),
    ("douet_sceaux", "Douët d'Arcq, Collection de sceaux (Archives de l'Empire, 1863-1868)",
     'title:("collection de sceaux") AND (creator:(douet) OR creator:(arcq))', ["sceaux"], None, (1863, 1868)),
    ("demay_costume", "Demay, Le costume au moyen âge d'après les sceaux (1880)",
     'title:("costume au moyen age d\'apres les sceaux") OR (creator:(demay) AND title:(sceaux))', ["sceaux"], "demay", (1880, 1880)),
    ("wailly_elements", "Wailly, Éléments de paléographie (1838)",
     'title:("elements de paleographie") AND creator:(wailly)', ["paleographie"], "wailly", (1838, 1838)),
    ("giry_manuel", "Giry, Manuel de diplomatique (1894)",
     'title:("manuel de diplomatique")', ["diplomatique"], "giry", (1894, 1894)),
    ("bresslau_handbuch", "Bresslau, Handbuch der Urkundenlehre für Deutschland und Italien (1889 ; 1912-1931)",
     'title:("handbuch der urkundenlehre")', ["urkundenlehre"], "bresslau", (1889, 1931)),
    ("havet_questions", "Havet, Questions mérovingiennes (1885-1896)",
     'title:("questions merovingiennes") OR title:("questions mérovingiennes")', ["questions", "merovingiennes"], None, (1885, 1896)),
    # sigillographie (D-025 : atlas sigillaire royal) — ouvrages du domaine public
    ("posse_siegel", "Posse, Die Siegel der deutschen Kaiser und Könige von 751 bis 1806 (1909-1913)",
     'title:("siegel der deutschen kaiser")', ["siegel", "kaiser"], None, (1909, 1913)),
    ("roemer_siegel", "Die Siegel der deutschen Kaiser, Könige und Gegenkönige (1851)",
     'title:("siegel der deutschen kaiser")', ["siegel", "kaiser"], None, (1851, 1851)),
    ("heffner_siegel", "Heffner, Die deutschen Kaiser- und Königs-Siegel (1875)",
     'title:("kaiser- und konigs-siegel") OR (creator:(heffner) AND title:(siegel))', ["siegel"], None, (1875, 1875)),
    ("tresor_sceaux_rois", "Trésor de numismatique et de glyptique : sceaux des rois et reines de France (1834-1858)",
     'title:("tresor de numismatique") OR title:("trésor de numismatique")', ["numismatique"], None, (1834, 1858)),
    ("vrais_portraits", "Les vrais portraits des rois de France tirez de leurs monumens, sceaux… (1636)",
     'title:("vrais portraits des rois")', ["portraits", "rois"], None, (1636, 1636)),
    ("lecoy_sceaux", "Lecoy de la Marche, Les sceaux (1889)",
     'creator:(lecoy) AND title:(sceaux)', ["sceaux"], "lecoy", (1889, 1889)),
    ("roman_sigillographie", "Roman, Manuel de sigillographie française (1912)",
     'title:("manuel de sigillographie")', ["sigillographie"], None, (1912, 1912)),
    ("seyler_siegel", "Seyler, Geschichte der Siegel (1894)",
     'creator:(seyler) AND title:(siegel)', ["siegel"], "seyler", (1894, 1894)),
    ("ilgen_sphragistik", "Ilgen, Sphragistik (1906-1912)",
     'title:(sphragistik)', ["sphragistik"], None, (1906, 1912)),
    ("ewald_siegelkunde", "Ewald, Siegelkunde (1914)",
     'title:(siegelkunde)', ["siegelkunde"], None, (1914, 1914)),
    ("demay_inventaires", "Demay, Inventaires des sceaux (Flandre 1873, Artois et Picardie 1877, Normandie 1881, Clairambault 1885)",
     'creator:(demay) AND title:("inventaire des sceaux")', ["inventaire", "sceaux"], "demay", (1873, 1886)),
    ("tardif_monuments", "Tardif, Monuments historiques. Cartons des rois (1866)",
     'title:("monuments historiques") AND creator:(tardif)', ["monuments"], "tardif", (1866, 1866)),
]


# Identifiants retenus après contrôle des candidats (titre, auteur, date, tome ; un exemplaire par
# tome). Bouquet : série « sim_ » (Serials in Microfilm), seule série complète t. 1-24, une copie par tome.
CURATED = {
    # L'édition Pertz (1872) n'est pas sur Internet Archive (recherches du 2026-12-06) ; l'identifiant
    # trouvé sous ce titre est le compte rendu critique de Sickel (1873, 92 p.), classé à part.
    "sickel_critique_mgh": ["monumentagerman00sickgoog"],
    "halphen_lot_lothaire": ["recueildesactesd00fran"],
    "lauer_louis4": ["recueildesactes00fran"],
    "mgh_dd_germ": ["monumentagerma01geseuoft", "monumentagerma02geseuoft", "monumentagediplo03geseuoft",
                    "monumentagediplo04geseuoft"],
    "sickel_acta": ["bub_gb_2wgMAAAAYAAJ", "bub_gb_eYc8AAAAcAAJ"],
    "bm_regesta": ["dieregestendeska01bhme"],
    "capitularia": ["capitulariaregum01bore", "capitulariaregum02bore"],
    "prou_philippe1": ["recueildesacte00fran"],
    "luchaire_louis7": ["etudessurlesacte0000unse"],
    "soehnee_henri1": ["cataloguedesacte00soeh"],
    "delisle_pa": ["cataloguedesacte00deli"],
    "teulet_layettes": ["layettesdutrso00teuluoft"],
    "bouquet_rhf": [f"sim_academie-des-inscriptions-et-belles-lettres-paris_{y}_{v}" for y, v in (
        (1869, 1), (1869, 2), (1869, 3), (1869, 4), (1869, 5), (1870, 6), (1870, 7), (1871, 8), (1874, 9),
        (1874, 10), (1876, 11), (1877, 12), (1869, 13), (1877, 14), (1878, 15), (1878, 16), (1878, 17),
        (1879, 18), (1880, 19), (1840, 20), (1855, 21), (1865, 22), (1876, 23))]
        + ["sim_academie-des-inscriptions-et-belles-lettres-paris_1904_24_part-1",
           "sim_academie-des-inscriptions-et-belles-lettres-paris_1904_24_part-2"],
    "douet_sceaux": ["collectiondescea01doue", "collectiondescea02doue", "collectiondescea03doue"],
    "demay_costume": ["lecostumeaumoyen00dema"],
    "wailly_elements": ["lmentsdepalograp001wail", "lmentsdepalograp002wail"],
    "giry_manuel": ["manueldediploma00girygoog"],
    "bresslau_handbuch": ["handbuchderurkun01bres", "handbuchderurkun00bresuoft", "Bresslau"],
    "havet_questions": ["bub_gb_BODQAAAAMAAJ"],
    "prou_manuel": ["manueldepalog00prou"],
    "mabillon": ["gri_33125008690477", "gri_33125008690535"],
    # sigillographie (D-025) : Posse 1909-1913, Heffner 1875 et le Trésor de numismatique (1834) introuvables sur IA (2026-12-07)
    "roemer_siegel": ["diesiegelderdeu00bgoog"],
    "vrais_portraits": ["bub_gb_jsTkKAqCZoQC"],
    "lecoy_sceaux": ["LesSceaux"],
    "roman_sigillographie": ["manueldesigillog00roma"],
    "seyler_siegel": ["11842750bsb"],
    "ilgen_sphragistik": ["bub_gb_z7K2AAAAIAAJ"],
    "ewald_siegelkunde": ["bub_gb_sx6GAAAAMAAJ"],
    "demay_inventaires": ["DemayInventaireDesSceaux", "inventairedessce01dema", "inventairedessce02dema", "inventairedessce01demauoft"],
    "nouveau_traite": ["b30454578_0001", "nouveautraitdedi02tous", "nouveautraitdedi03tous", "nouveautraitdedi04tous",
                       "nouveautraitdedi05tous", "nouveautraitdedi06tous"],
}
REFERENCE_WORKS = {"roemer_siegel", "vrais_portraits", "lecoy_sceaux", "roman_sigillographie", "seyler_siegel",
                   "ilgen_sphragistik", "ewald_siegelkunde", "demay_inventaires", "giry_manuel", "bresslau_handbuch", "havet_questions", "prou_manuel", "mabillon", "nouveau_traite",
                   "wailly_elements", "demay_costume", "sickel_critique_mgh"}
LABELS_EXTRA = {
    "halphen_lot_lothaire": "Halphen et Lot, Recueil des actes de Lothaire et de Louis V (954-987), 1908",
    "lauer_louis4": "Lauer, Recueil des actes de Louis IV (936-954), 1914",
    "sickel_critique_mgh": "Th. Sickel, compte rendu critique de MGH, Diplomatum imperii t. I (éd. Pertz) — 1873",
    "mgh_dd_germ": "MGH, Diplomata regum et imperatorum Germaniae, t. 1–4 (série publiée à partir de 1879)",
    "prou_manuel": "Prou, Manuel de paléographie latine et française (1892)",
    "mabillon": "Mabillon, De re diplomatica libri VI (1709) et Supplementum (1704)",
    "nouveau_traite": "Tassin et Toustain, Nouveau traité de diplomatique (1750-1765)",
}


def ia_search(q: str) -> list[dict]:
    u = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(
        {"q": f"({q}) AND mediatype:texts", "fl[]": ["identifier", "title", "volume", "year", "date", "creator"],
         "rows": 500, "output": "json"}, doseq=True)
    return get_json(u, timeout=120)["response"]["docs"]


def _year(d: dict) -> int | None:
    for k in ("year", "date"):
        m = re.search(r"\b(1[5-9]\d\d)\b", str(d.get(k) or ""))
        if m:
            return int(m.group(1))
    return None


def judge(d: dict, must: list[str], author: str | None, years: tuple[int, int]) -> tuple[bool, str]:
    t = fold(str(d.get("title") or ""))
    missing = [w for w in must if w not in t]
    if missing:
        return False, f"titre sans {missing}"
    if author and author not in fold(" ".join(d.get("creator") if isinstance(d.get("creator"), list) else [str(d.get("creator") or "")])):
        return False, f"auteur attendu « {author} » absent"
    y = _year(d)
    if y is None or not (years[0] <= y <= years[1]):
        return False, f"date {y} hors de {years[0]}-{years[1]}"
    return True, "titre, auteur et date concordants"


def load_djvu(ident: str) -> dict:
    """Repli quand la couche hOCR manque : `<id>_djvu.xml` (un OBJECT par feuillet, mots par ligne).
    Même cache et même contrôle robots.txt que `ia_volumes.load_volume` ; pas de pagination imprimée."""
    import hashlib
    import xml.etree.ElementTree as ET
    from karolin.sources.ia_volumes import LIT
    from karolin.sources.readonly_http import request
    from karolin.sources.robots import allowed
    out, meta_p = LIT / f"{ident}.pages.jsonl", LIT / f"{ident}.meta.json"
    if out.exists() and meta_p.exists():
        return {"pages": [json.loads(l) for l in out.open(encoding="utf-8")], "meta": json.loads(meta_p.read_text())}
    d = get_json(f"https://archive.org/metadata/{ident}", timeout=60)
    m = d.get("metadata") or {}
    info = {"ident": ident, "meta": {k: m.get(k) for k in ("title", "volume", "date", "year", "creator", "publisher",
            "licenseurl", "possible-copyright-status", "access-restricted-item", "imagecount")}}
    if str(m.get("access-restricted-item", "")).lower() == "true":
        return {"meta": info | {"status": "prêt contrôlé (non contourné)"}}
    name = f"{ident}_djvu.xml"
    if name not in {f["name"] for f in d.get("files", [])}:
        return {"meta": info | {"status": "ni hOCR ni DjVu XML"}}
    url = f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"
    ok, why = allowed(url)
    if not ok:
        return {"meta": info | {"status": f"refusé : {why}"}}
    st, _, b = request(url, timeout=300)
    if st != 200:
        return {"meta": info | {"status": f"inaccessible (HTTP {st})"}}
    root = ET.fromstring(b)
    pages = []
    for i, obj in enumerate(root.iter("OBJECT")):
        lines = [" ".join((w.text or "").strip() for w in ln.iter("WORD")) for ln in obj.iter("LINE")]
        pages.append({"page": i, "label": None, "text": "\n".join(l for l in lines if l)})
    LIT.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    info |= {"status": "texte extrait", "layer": "DjVu XML", "sha256_searchtext": hashlib.sha256(b).hexdigest()}
    meta_p.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return {"pages": pages, "meta": info}


def acquired_elsewhere(ident: str) -> str | None:
    """Publication d'un autre registre de couverture dont le texte vient déjà de ce volume IA."""
    for f in sorted(BIB.glob("coverage_*.jsonl")):
        if f.name == "coverage_editions.jsonl":
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") != "texte extrait":
                continue
            if r.get("doc_id") == ident or str(r.get("pages_path", "")).endswith(f"/{ident}.pages.jsonl"):
                return r["pub_id"]
    return None


def acquire(key: str, label: str, ident: str, cov: dict) -> dict:
    pid = f"pub:iavol:{ident}"
    other = acquired_elsewhere(ident)
    if other:
        cov.pop(pid, None)
        return {"edition": key, "identifier": ident, "status": f"déjà dans la mémoire sous {other} (pas de doublon)"}
    if pid in cov and cov[pid].get("status") == "texte extrait":
        return {"edition": key, "identifier": ident, "status": "déjà acquis"}
    v = load_volume(ident)
    if "pages" not in v and "hOCR" in str((v.get("meta") or {}).get("status")):
        v = load_djvu(ident)
    meta = (v.get("meta") or {}).get("meta") or {}
    st = "texte extrait" if "pages" in v else f"localisé ({(v.get('meta') or {}).get('status')})"
    creator = meta.get("creator")
    rec = {"pub_id": pid, "doc_id": ident, "status": st, "edition": key, "rights": rights_for(meta),
           "publication": {"title": meta.get("title"), "authors": "; ".join(creator) if isinstance(creator, list) else str(creator or ""),
                           "year": str(_year(meta) or ""), "venue": "Internet Archive",
                           "url": f"https://archive.org/details/{ident}", "category": ("ouvrage de référence" if key in REFERENCE_WORKS else "édition de sources"),
                           "volume": meta.get("volume"), "edition_label": label}}
    if "pages" in v:
        rec |= {"pages": len(v["pages"]), "chars": sum(len(p["text"]) for p in v["pages"]),
                "pages_path": f"data/literature/iavol/{ident}.pages.jsonl",
                "sha256": (v.get("meta") or {}).get("sha256_searchtext")}
    cov[pid] = rec
    return {"edition": key, "identifier": ident, "status": st, "pages": rec.get("pages"), "rights_E": rec["rights"]["E"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true", help="recherche et décisions motivées, sans acquisition")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    only = set(filter(None, a.only.split(",")))
    cov_p, cand_p = BIB / "coverage_editions.jsonl", BIB / "editions_candidates.jsonl"
    labels = {k: lab for k, lab, *_ in TARGETS} | LABELS_EXTRA
    if a.search:
        decisions = []
        for key, label, q, must, author, years in TARGETS:
            if only and key not in only:
                continue
            for d in sorted(ia_search(q), key=lambda x: str(x.get("identifier"))):
                ok, why = judge(d, must, author, years)
                decisions.append({"edition": key, "identifier": d.get("identifier"), "title": d.get("title"),
                                  "volume": d.get("volume"), "year": _year(d), "accepted": ok, "reason": why,
                                  "curated": d.get("identifier") in CURATED.get(key, [])})
            time.sleep(0.5)
        with cand_p.open("w", encoding="utf-8") as f:
            for d in decisions:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(json.dumps({"candidats": len(decisions), "retenus": sum(d["accepted"] for d in decisions)}))
        return
    cov = {}
    if cov_p.exists():
        for l in cov_p.open(encoding="utf-8"):
            r = json.loads(l)
            cov[r["pub_id"]] = r
    for key, ids in CURATED.items():
        if only and key not in only:
            continue
        for ident in ids:
            try:
                res = acquire(key, labels.get(key, key), ident, cov)
            except Exception as e:
                res = {"edition": key, "identifier": ident, "status": f"erreur ({str(e)[:100]})"}
            print(json.dumps(res, ensure_ascii=False), file=sys.stderr, flush=True)
            with cov_p.open("w", encoding="utf-8") as f:
                for r in cov.values():
                    f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
