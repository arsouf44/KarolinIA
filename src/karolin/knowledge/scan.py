"""Passe unique sur toute la littérature en texte : questions ouvertes, légendes de sceaux, monogrammes.

Sorties (tables de knowledge/karolin.db + JSONL dans data/knowledge/, hors dépôt) :
- `lit_open_question` : phrases où un auteur déclare une question non résolue, un débat, une énigme,
  un point inexpliqué ou une étude à faire (indices fr, de, en, it ; `entities.OPEN_CUES`), dans un
  passage du domaine (thème ou souverain nommé dans la phrase ou ses voisines) ;
- `lit_legend_mention` : légendes sigillaires citées (suite en capitales contenant un mot de
  titulature, ou texte introduit par « légende », « Umschrift », « legend »…), avec le nom latin lu
  dans la légende et les souverains nommés autour ;
- `lit_monogram_mention` : phrases qui parlent d'un monogramme, avec les souverains nommés autour.

Chaque ligne porte publication, page (et folio imprimé si connu), extrait court (≤ 280 caractères).
Le dépôt public ne reçoit que des comptes et les lectures de légendes (textes médiévaux), jamais les
extraits (`research/knowledge/*_summary.json`).

Rattachement aux souverains : candidats par formes de nom (voir `entities`), jamais forcé. Les
paliers de pertinence (D-021) servent à ignorer les pages hors sujet pour les questions ouvertes.

Usage : python -m karolin.knowledge.scan [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import time
from pathlib import Path

from karolin.knowledge.entities import CORE_TOPICS, CUE_RE, NEGATED, OPEN_RE, fold, sovereigns_in, topics_in

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "knowledge" / "karolin.db"
OUT = ROOT / "data" / "knowledge"
SUMMARY = ROOT / "research" / "knowledge"
RELEVANCE = ROOT / "data" / "training" / "relevance_pages.jsonl"
SNIP = 280

ROYAL_WORDS = r"(?:REX|REGIS|REGEM|REGINA|REGINE|REGINAE|IMP|IMPERATOR|IMPERATORIS|IMPERATRIX|AVG|AUG|AVGVSTVS|AUGUSTUS|GRATIA|GRA|DEI|FRANCORVM|FRANCORUM|FRANCOR|XPE|PROTEGE|SIGILLVM|SIGILLUM|SECRETVM|SECRETUM|ROMANORVM|ROMANORUM)"
CAPS_RUN = re.compile(r"(?:[+✠•·]\s*)?(?:[A-ZÆŒ][A-ZÆŒ'’.:•·]{0,20}[\s,]+){2,16}[A-ZÆŒ][A-ZÆŒ'’.:•·]{0,20}")
ROYAL_IN_CAPS = re.compile(rf"\b{ROYAL_WORDS}\b")
CUE_LEGEND = re.compile(r"(?i)(l[ée]gende|umschrift|legende|legend|inscription|inschrift|leggenda)\s*(?:[:,]|porte|lit|reads|lautet|est|was)?\s*[«\"“„:]?\s*")
LEGEND_WORDS = re.compile(r"(?i)\b(rex|regis|regem|regina|imperator|imperatoris|augustus|gratia|francorum|xpe|christe|protege|sigillum|secretum)\b")
LATIN_NAMES = {
    "karolus": r"\b[CK]AR(?:O|OL)?L(?:V|U)S\b|\b[CK]AROL[VU]M\b|\b[CK]AROL[IY]\b|\bKARLVS\b",
    "hludowicus": r"\bH?L[VU]D(?:O|OV|OVV|OW|OVu|OU)[VWU]*IC[VU][SM]\b|\bH?L[VU]DOVVIC\w*|\bLVDOVIC\w*|\bLUDOVIC\w*|\bHLVDOVVIC\w*|\bCHLODOVIC\w*",
    "lotharius": r"\bH?LOTH?ARI[VU][SM]\b|\bH?LOTHARI\b|\bLOTARI\w*",
    "pippinus": r"\bP[IE]PP?IN[VU][SM]\b|\bPIPINI\b",
    "karlomannus": r"\b[CK]AR(?:L|LO)MANN?[VU][SM]\b|\bKARLOMANNI\b",
    "odo": r"\bODO\b|\bODONIS\b",
    "rodulfus": r"\bR[AO]D[VU]LF[VU][SM]\b",
    "robertus": r"\bROTB?ERT[VU][SM]\b|\bROBERT[VU][SM]\b",
    "hugo": r"\bH[VU]GO\b",
    "henricus": r"\bHE[IY]?NRIC[VU][SM]\b|\bHENRIC\w*",
    "philippus": r"\bPH(?:I|E)LIPP?[VU][SM]\b|\bPHILIPPI\b",
    "iohannes": r"\b[IJ]OHANN?ES\b",
    "arnulfus": r"\bARN[VU]LF[VU][SM]\b|\bARNOLF[VU][SM]\b",
    "zuentiboldus": r"\bZ[VW]ENTIBOLD\w*",
    "conradus": r"\bC[H]?[VU]?ONRAD[VU][SM]\b",
    "otto": r"\bOTTO\b|\bOTTONIS\b",
    "childericus": r"\bCHILD[IE]RIC\w*",
    "childebertus": r"\bCHILDEBERT\w*",
    "dagobertus": r"\bDAGOBERT\w*",
    "chlotharius": r"\bCHLOTH?(?:A|ACH)ARI\w*|\bCLOTHARI\w*",
    "chlodoveus": r"\bCHLODOV\w*|\bCLODOV\w*",
    "theudericus": r"\bTHE[VU]?DERIC\w*|\bTHEODERIC\w*",
    "chilpericus": r"\bCHILPERIC\w*",
    "boso": r"\bBOSO\b",
    "regina": r"\bREGIN(?:A|E|AE)\b",
}
LATIN_RE = {k: re.compile(v) for k, v in LATIN_NAMES.items()}
SEAL_RE = re.compile(r"\b(?:sceau|sceaux|contre-sceau\w*|siegel\w*|rucksiegel\w*|seal|seals|counterseal\w*|bulle d'or|bulle de plomb|"
                     r"goldbulle\w*|bleibulle\w*|matrice\w*|typar\w*|empreinte\w*|sigillum|sigillo|anneau sigillaire|siegelring\w*)\b")
# traits d'observation sigillaire (pour l'atlas) : repérés dans la phrase
SEAL_FEATURES = {k: re.compile(v) for k, v in {
    "forme_ronde": r"\b(?:rond|ronde|rund|round|circulaire)\b", "forme_ovale": r"\b(?:ovale|oval)\b",
    "dimensions": r"\b\d{2,3}\s?(?:mm|mill|millim)",
    "cire": r"\b(?:cire|wachs\w*|wax)\b", "plomb_or": r"\b(?:plomb|blei\w*|lead|gold\w*|golden|chrysobull\w*)\b|\b(?:en|d') ?or\b",
    "plaque": r"\bplaqu\w*|aufgedr\w*|applied", "pendant": r"\bpendant\w*|anhang\w*|hanging|lacs|queue",
    "buste": r"\bbuste\w*|brustbild\w*|bust\b", "trone_majeste": r"\btrone\w*|majeste|thron\w*|throne|majestat\w*",
    "equestre": r"\bequestre\w*|reiter\w*|equestrian", "couronne": r"\bcouronn\w*|krone\w*|crown\w*|diadem\w*",
    "sceptre": r"\bsceptre\w*|zepter\w*|scepter\w*", "lys": r"\blys\b|\blis\b|lilie\w*|fleur\w* de l",
    "globe": r"\bglobe\w*|reichsapfel\w*|\borb\b", "laure": r"\blaur\w*|lorbeer\w*",
    "intaille_antique": r"\bintaille\w*|gemme\w*|antique\w*|antik\w*|intaglio\w*|camee\w*|cameo\w*",
    "cristal": r"\bcristal\w*|kristall\w*|crystal\w*", "contre_sceau": r"\bcontre-sceau\w*|rucksiegel\w*|counterseal\w*|revers\w*",
    "legende": r"\blegende\w*|umschrift\w*|legend\w*|inscription\w*",
    "faux": r"\bfaux\b|falsch\w*|forg\w*|surmoul\w*|nachgeahmt\w*",
    "matrice": r"\bmatrice\w*|typar\w*|stempel\w*|matrix",
}.items()}


def clean(text: str) -> str:
    text = re.sub(r"-\s*\n\s*(?=[a-zà-ÿ])", "", text or "")
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-ÝÆŒ«\"“(0-9])", text) if s]


def snippet(s: str, center: int | None = None) -> str:
    if len(s) <= SNIP:
        return s
    c = len(s) // 2 if center is None else center
    a = max(0, min(len(s) - SNIP, c - SNIP // 2))
    return ("…" if a else "") + s[a:a + SNIP].strip() + ("…" if a + SNIP < len(s) else "")


def norm_legend(s: str) -> str:
    s = fold(s).upper().replace("V", "U").replace("J", "I")
    s = re.sub(r"[^A-Z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def latin_names(s: str) -> list[str]:
    up = s.upper()
    return [k for k, r in LATIN_RE.items() if r.search(up)]


def load_tiers() -> dict:
    tiers = {}
    if RELEVANCE.exists():
        with RELEVANCE.open() as f:
            for line in f:
                r = json.loads(line)
                tiers[(r["publication_id"], r["page"])] = r["tier"]
    return tiers


def legends_in(text: str) -> list[tuple[str, int]]:
    """(légende, position) : suites en capitales avec mot de titulature, et textes introduits par un
    mot « légende » contenant un mot de titulature."""
    out = []
    for m in CAPS_RUN.finditer(text):
        run = m.group(0).strip(" ,")
        if ROYAL_IN_CAPS.search(run.replace("V", "U") + " " + run) and len(re.findall(r"[A-Z]{3,}", run)) >= 2:
            out.append((run[:160], m.start()))
    for m in CUE_LEGEND.finditer(text):
        tail = text[m.end():m.end() + 200]
        seg = re.split(r"[»\"”;]|\.\s|\s[—–]\s|\(", tail)[0]
        words = seg.split()[:16]
        seg = " ".join(words)
        if len(words) >= 2 and LEGEND_WORDS.search(seg) and not any(seg[:40] in o[0] or o[0][:40] in seg for o in out):
            out.append((seg[:160], m.end()))
    return out


def scan(limit: int | None = None) -> dict:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    tiers = load_tiers()
    OUT.mkdir(parents=True, exist_ok=True)
    fq = (OUT / "open_questions.jsonl").open("w", encoding="utf-8")
    fl = (OUT / "legend_mentions.jsonl").open("w", encoding="utf-8")
    fm = (OUT / "monogram_mentions.jsonl").open("w", encoding="utf-8")
    fs_ = (OUT / "seal_passages.jsonl").open("w", encoding="utf-8")
    cnt = collections.Counter()
    by_sov = collections.defaultdict(collections.Counter)
    by_topic_q = collections.Counter()
    by_cat = collections.Counter()
    legends = collections.defaultdict(lambda: {"readings": collections.Counter(), "pubs": set(), "pages": 0,
                                               "names": collections.Counter(), "context_sovereigns": collections.Counter()})
    t0 = time.time()
    q = "SELECT publication_id, page, label, text FROM literature_page"
    if limit:
        q += f" LIMIT {int(limit)}"
    for n, row in enumerate(con.execute(q), 1):
        pid, page, label = row["publication_id"], row["page"], row["label"]
        raw = row["text"] or ""
        if len(raw) < 80:
            continue
        cnt["pages"] += 1
        text = clean(raw)
        ftext = fold(text)
        tier = tiers.get((pid, page))
        has_open = tier != "hors_sujet" and OPEN_RE.search(ftext) is not None
        has_mono = "monogram" in ftext or "vollziehungsstrich" in ftext
        has_seal = bool(SEAL_RE.search(ftext)) and tier != "hors_sujet"
        has_leg = ROYAL_IN_CAPS.search(text) is not None or ("gende" in ftext or "umschrift" in ftext or "legend" in ftext or "inscri" in ftext)
        if not (has_open or has_mono or has_leg or has_seal):
            continue
        sents = sentences(text) if (has_open or has_mono or has_seal) else []
        fsents = [fold(s) for s in sents]
        ref = {"publication_id": pid, "page": page, "label": label, "tier": tier}
        if has_open:
            for i, (s, fs) in enumerate(zip(sents, fsents)):
                m = next((x for x in OPEN_RE.finditer(fs) if not NEGATED.search(fs[max(0, x.start() - 30):x.start()])), None)
                if not m:
                    continue
                window = " ".join(fsents[max(0, i - 1):i + 2])
                tops, sovs = topics_in(window), sovereigns_in(window)
                if not CORE_TOPICS.intersection(tops):
                    continue
                if tier not in ("coeur", "pertinent") and not (tier == "peripherique" and sovs):
                    continue
                cats = [k for k, r in CUE_RE.items() if r.search(fs)]
                rec = dict(ref, cue=m.group(0), categories=cats, topics=tops, sovereigns=sorted(sovs),
                           snippet=snippet(s, m.start()), sentence_chars=len(s))
                fq.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt["open_questions"] += 1
                for t in tops:
                    by_topic_q[t] += 1
                for c in cats:
                    by_cat[c] += 1
                for sv in sovs:
                    by_sov[sv]["open_questions"] += 1
        if has_mono:
            for i, (s, fs) in enumerate(zip(sents, fsents)):
                if "monogram" not in fs and "vollziehungsstrich" not in fs:
                    continue
                window = " ".join(fsents[max(0, i - 2):i + 2])
                sovs = sovereigns_in(window)
                rec = dict(ref, sovereigns=sorted(sovs), topics=topics_in(fs), latin_names=latin_names(s),
                           snippet=snippet(s, fs.find("monogram")))
                fm.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt["monogram_mentions"] += 1
                for sv in sovs:
                    by_sov[sv]["monogram_mentions"] += 1
        if has_seal:
            for i, (s, fs) in enumerate(zip(sents, fsents)):
                if not SEAL_RE.search(fs):
                    continue
                sovs = sovereigns_in(" ".join(fsents[max(0, i - 1):i + 1]))
                if not sovs:
                    continue
                feats = [k for k, r in SEAL_FEATURES.items() if r.search(fs)]
                rec = dict(ref, sovereigns=sorted(sovs), features=feats, latin_names=latin_names(s),
                           snippet=snippet(s, SEAL_RE.search(fs).start()))
                fs_.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt["seal_passages"] += 1
                for sv in sovs:
                    by_sov[sv]["seal_passages"] += 1
        if has_leg:
            for leg, pos in legends_in(text):
                ctx = fold(text[max(0, pos - 700):pos + 400])
                if not re.search(r"sceau|sigill|siegel|seal|bulle|bulla|matrice|empreinte|legende|umschrift|legend|typar", ctx):
                    continue
                nl = norm_legend(leg)
                if len(nl) < 8:
                    continue
                sovs = sovereigns_in(ctx)
                names = latin_names(leg)
                rec = dict(ref, legend=leg, normalized=nl, latin_names=names, context_sovereigns=sorted(sovs),
                           snippet=snippet(text[max(0, pos - 140):pos + 200]))
                fl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt["legend_mentions"] += 1
                L = legends[nl]
                L["readings"][leg] += 1
                L["pubs"].add(pid)
                L["pages"] += 1
                for k in names:
                    L["names"][k] += 1
                for sv in sovs:
                    L["context_sovereigns"][sv] += 1
                    by_sov[sv]["legend_mentions"] += 1
        if n % 20000 == 0:
            print(f"{n} pages lues, {dict(cnt)} ({time.time() - t0:.0f}s)", flush=True)
    for f in (fq, fl, fm, fs_):
        f.close()
    load_tables(con)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    legend_list = sorted(({"normalized": k, "readings": dict(v["readings"].most_common(5)),
                           "publications": len(v["pubs"]), "pages": v["pages"],
                           "latin_names": dict(v["names"]), "context_sovereigns": dict(v["context_sovereigns"].most_common(5))}
                          for k, v in legends.items()), key=lambda x: (-x["publications"], -x["pages"]))
    summary = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "counts": dict(cnt),
               "open_questions_by_topic": dict(by_topic_q.most_common()),
               "open_questions_by_category": dict(by_cat.most_common()),
               "by_sovereign": {k: dict(v) for k, v in sorted(by_sov.items(), key=lambda kv: -sum(kv[1].values()))},
               "distinct_legends": len(legend_list),
               "note": "rattachements aux souverains = candidats par formes de nom ; extraits hors dépôt (data/knowledge/)"}
    (SUMMARY / "scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    (SUMMARY / "seal_legends_readings.json").write_text(json.dumps(
        {"note": "lectures de légendes sigillaires relevées dans la littérature (textes médiévaux ; références dans la base)",
         "legends": legend_list}, ensure_ascii=False, indent=1) + "\n")
    return summary


def load_tables(con: sqlite3.Connection) -> None:
    con.executescript("""
    DROP TABLE IF EXISTS lit_open_question; DROP TABLE IF EXISTS lit_legend_mention; DROP TABLE IF EXISTS lit_monogram_mention;
    DROP TABLE IF EXISTS lit_seal_passage;
    CREATE TABLE lit_seal_passage (id INTEGER PRIMARY KEY, publication_id TEXT, page INTEGER, label TEXT, tier TEXT,
        sovereigns TEXT, features TEXT, latin_names TEXT, snippet TEXT);
    CREATE TABLE lit_open_question (id INTEGER PRIMARY KEY, publication_id TEXT, page INTEGER, label TEXT, tier TEXT,
        cue TEXT, categories TEXT, topics TEXT, sovereigns TEXT, snippet TEXT, score_pertinence REAL);
    CREATE TABLE lit_legend_mention (id INTEGER PRIMARY KEY, publication_id TEXT, page INTEGER, label TEXT, tier TEXT,
        legend TEXT, normalized TEXT, latin_names TEXT, context_sovereigns TEXT, snippet TEXT);
    CREATE TABLE lit_monogram_mention (id INTEGER PRIMARY KEY, publication_id TEXT, page INTEGER, label TEXT, tier TEXT,
        sovereigns TEXT, topics TEXT, latin_names TEXT, snippet TEXT);
    """)
    def rows(name):
        with (OUT / name).open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    con.executemany("INSERT INTO lit_open_question (publication_id,page,label,tier,cue,categories,topics,sovereigns,snippet) VALUES (?,?,?,?,?,?,?,?,?)",
                    ((r["publication_id"], r["page"], r["label"], r["tier"], r["cue"], json.dumps(r["categories"]), json.dumps(r["topics"]),
                      json.dumps(r["sovereigns"]), r["snippet"]) for r in rows("open_questions.jsonl")))
    con.executemany("INSERT INTO lit_legend_mention (publication_id,page,label,tier,legend,normalized,latin_names,context_sovereigns,snippet) VALUES (?,?,?,?,?,?,?,?,?)",
                    ((r["publication_id"], r["page"], r["label"], r["tier"], r["legend"], r["normalized"],
                      json.dumps(r["latin_names"]), json.dumps(r["context_sovereigns"]), r["snippet"]) for r in rows("legend_mentions.jsonl")))
    con.executemany("INSERT INTO lit_monogram_mention (publication_id,page,label,tier,sovereigns,topics,latin_names,snippet) VALUES (?,?,?,?,?,?,?,?)",
                    ((r["publication_id"], r["page"], r["label"], r["tier"], json.dumps(r["sovereigns"]), json.dumps(r["topics"]),
                      json.dumps(r["latin_names"]), r["snippet"]) for r in rows("monogram_mentions.jsonl")))
    con.executemany("INSERT INTO lit_seal_passage (publication_id,page,label,tier,sovereigns,features,latin_names,snippet) VALUES (?,?,?,?,?,?,?,?)",
                    ((r["publication_id"], r["page"], r["label"], r["tier"], json.dumps(r["sovereigns"]), json.dumps(r["features"]),
                      json.dumps(r["latin_names"]), r["snippet"]) for r in rows("seal_passages.jsonl")))
    con.executescript("""
    CREATE INDEX IF NOT EXISTS ix_oq_pub ON lit_open_question(publication_id);
    CREATE INDEX IF NOT EXISTS ix_lm_norm ON lit_legend_mention(normalized);
    """)
    con.commit()
    for t in DEDUP_TABLES:
        mark_duplicates(con, t)
    try:   # filtre appris des questions ouvertes (plongements e5 sur CPU, ~2 min la première fois)
        from karolin.knowledge.oq_filter import build as build_filter
        con.commit()
        build_filter(DB)
    except Exception as e:  # le relevé reste utilisable sans le filtre (score NULL = non filtré)
        print(f"filtre des questions ouvertes non construit : {type(e).__name__}: {e}")


def _bigrams(text: str) -> set:
    w = re.findall(r"[a-z]{3,}", fold(text or ""))
    return {(w[i], w[i + 1]) for i in range(len(w) - 1)}


def mark_duplicates(con: sqlite3.Connection, table: str, threshold: float = 0.5) -> dict:
    """Même passage relevé dans deux publications (autre numérisation, réimpression, tiré à part) : colonne
    `doublon_de` = identifiant du passage retenu (palier « coeur » d'abord, puis le plus petit identifiant).
    Critère : Jaccard des bigrammes de mots repliés ≥ `threshold` entre publications différentes (comparé à
    l'identité sémantique e5 ≥ 0,95 sur les questions ouvertes : 157 paires communes sur 163 et 177)."""
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    if "doublon_de" not in cols:
        con.execute(f"ALTER TABLE {table} ADD COLUMN doublon_de INTEGER")
    con.execute(f"UPDATE {table} SET doublon_de = NULL")
    rows = con.execute(f"SELECT id, publication_id, tier, snippet FROM {table} ORDER BY id").fetchall()
    sh = [_bigrams(r[3]) for r in rows]
    index = collections.defaultdict(list)
    for i, g in enumerate(sh):
        for b in g:
            index[b].append(i)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, g in enumerate(sh):
        if len(g) < 4:
            continue
        cnt = collections.Counter(j for b in g for j in index[b] if j > i)
        for j, c in cnt.items():
            if rows[i][1] != rows[j][1] and c / len(g | sh[j]) >= threshold:
                parent[find(j)] = find(i)
    groups = collections.defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    n_dup = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = min(members, key=lambda i: (rows[i][2] != "coeur", rows[i][0]))
        for i in members:
            if i != keep:
                con.execute(f"UPDATE {table} SET doublon_de = ? WHERE id = ?", (rows[keep][0], rows[i][0]))
                n_dup += 1
    con.commit()
    return {"table": table, "passages": len(rows), "doublons": n_dup}


DEDUP_TABLES = ("lit_open_question", "lit_legend_mention", "lit_monogram_mention", "lit_seal_passage")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dedupe-only", action="store_true", help="marquer les doublons sans relire la littérature")
    a = ap.parse_args(argv)
    if a.dedupe_only:
        con = sqlite3.connect(DB)
        print(json.dumps([mark_duplicates(con, t) for t in DEDUP_TABLES], ensure_ascii=False, indent=1))
        return
    s = scan(a.limit)
    print(json.dumps({k: s[k] for k in ("counts", "open_questions_by_topic", "open_questions_by_category", "distinct_legends")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
