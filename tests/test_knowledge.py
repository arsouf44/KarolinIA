"""Connaissance de la littérature : entités, indices de question ouverte, nouveauté, fouille."""
import json
from karolin.knowledge.entities import CUE_RE, NEGATED, OPEN_RE, fold, sovereigns_in, topics_in
from karolin.knowledge.novelty import decompose
from karolin.knowledge.patterns import bh, family, roman_value, year_of
from karolin.knowledge.scan import latin_names, legends_in, norm_legend


def test_sovereign_forms_multilingual_and_unambiguous():
    t = fold("Karl der Kahle et Charles le Chauve ; Ludwig der Deutsche ; Louis VII ; Louis VI.")
    assert sovereigns_in(t) == {"charles2", "louis-germ", "louis7", "louis6"}
    assert sovereigns_in(fold("Charles et Louis, sans épithète")) == set()


def test_cues_by_category_and_negation():
    t = fold("On ignore pourquoi. Il est curieux que le sceau manque. Die Frage bleibt offen.")
    assert CUE_RE["question_ouverte"].search(t) and CUE_RE["anomalie"].search(t)
    s = fold("Ein solcher Vorgang ist an und für sich nicht ungewöhnlich")
    m = OPEN_RE.search(s)
    assert m and NEGATED.search(s[max(0, m.start() - 30):m.start()])


def test_topics():
    assert "sceau" in topics_in(fold("le sceau plaqué")) and "monogramme" in topics_in(fold("Monogramm"))


def test_legends_and_latin_names():
    found = legends_in("Le sceau porte la légende : + KAROLVS GRATIA DEI REX, autour du buste.")
    assert any("KAROLVS" in l for l, _ in found)
    assert "karolus" in latin_names("+ KAROLVS GRATIA DEI REX")
    assert norm_legend("+ KAROLVS GRATIA DEI REX") == "KAROLUS GRATIA DEI REX"


def test_novelty_decomposition():
    els = {(e["kind"], e["key"]) for e in decompose("Le sceau de Charles le Chauve porte une intaille en cristal de roche, 862")}
    assert ("souverain", "charles2") in els and ("notion", "sceau") in els and ("notion", "intaille") in els
    assert ("notion", "cristal") in els and ("annee", "862") in els


def test_roman_and_years():
    assert roman_value("M° C° LXXX° II°") == 1182
    assert year_of("Actum Parisius, anno ab incarnatione Domini M° C° LXXX V.", "") == 1185
    assert year_of("Data", "1188, 1er nov.") == 1188
    assert year_of("Data", "p. 530 de l'édition") is None


def test_bh_and_families():
    q = bh([0.01, 0.04, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in q) and q[0] <= q[3]
    assert family("sceau:conserve") == family("sceau:disparu") and family("inv_trinitas") == "inv_"


def test_duplicate_passages_across_publications():
    import sqlite3
    from karolin.knowledge.scan import mark_duplicates
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, publication_id TEXT, tier TEXT, snippet TEXT)")
    a = "Ces sceaux, n'étant pas annoncés dans les clauses finales des diplômes, on ignore comment on les désignait."
    b = "REX FRANCORVM Ces sccaux, n*étant pas annoncés dans les clauses finales des diplômes, on ignore comment on les désignait."
    con.executemany("INSERT INTO t VALUES (?,?,?,?)", [(1, "p1", "pertinent", a), (2, "p2", "coeur", b),
                                                       (3, "p3", "coeur", "Nous ignorons quand Étienne quitta la chancellerie royale."),
                                                       (4, "p1", "coeur", a)])
    r = mark_duplicates(con, "t")
    rows = dict(con.execute("SELECT id, doublon_de FROM t").fetchall())
    assert rows[1] == 2 and rows[2] is None and rows[3] is None   # même publication : pas un doublon entre publications
    assert r["doublons"] >= 1


def test_semantic_shard_merge(tmp_path):
    import hashlib
    import numpy as np
    import pytest
    from karolin.knowledge.semantic import merge_shards
    dirs = []
    for shard in (0, 1):
        d = tmp_path / f"s{shard}"
        d.mkdir()
        e = np.full((2, 4), shard, dtype=np.float16)
        np.save(d / "emb.npy", e)
        (d / "chunks.jsonl").write_text("".join(json.dumps({"id": f"seg{shard}{k}", "k": 0, "start": 0}) + "\n" for k in range(2)))
        man = {"shard": shard, "nshards": 2, "model": "m", "chunk_words": 160, "max_tokens": 256, "chunks": 2,
               "corpus_train_sha256": "abc", "stopped": None,
               "emb_sha256": hashlib.sha256((d / "emb.npy").read_bytes()).hexdigest(),
               "chunks_sha256": hashlib.sha256((d / "chunks.jsonl").read_bytes()).hexdigest()}
        (d / "MANIFEST.json").write_text(json.dumps(man))
        dirs.append(d)
    out = tmp_path / "index"
    r = merge_shards(dirs, out, corpus_sha256="abc")
    assert r["chunks"] == 4 and not r["partiel"] and np.load(out / "emb.npy").shape == (4, 4)
    with pytest.raises(ValueError):
        merge_shards(dirs[:1], tmp_path / "x")                 # tranche manquante
    with pytest.raises(ValueError):
        merge_shards(dirs, tmp_path / "y", corpus_sha256="zzz")  # autre corpus
    # série « c » (reprise) : complète une base arrêtée par le budget ; un morceau en double est refusé
    def series_c(name, ids, shard=0, nshards=1):
        d = tmp_path / name
        d.mkdir()
        np.save(d / "emb.npy", np.zeros((len(ids), 4), dtype=np.float16))
        (d / "chunks.jsonl").write_text("".join(json.dumps({"id": i, "k": 0, "start": 0}) + "\n" for i in ids))
        man = {"series": "c", "shard": shard, "nshards": nshards, "model": "m", "chunk_words": 160, "max_tokens": 256,
               "chunks": len(ids), "corpus_train_sha256": "abc", "stopped": None,
               "emb_sha256": hashlib.sha256((d / "emb.npy").read_bytes()).hexdigest(),
               "chunks_sha256": hashlib.sha256((d / "chunks.jsonl").read_bytes()).hexdigest()}
        (d / "MANIFEST.json").write_text(json.dumps(man))
        return d
    r = merge_shards(dirs + [series_c("c0", ["segc1", "segc2"])], tmp_path / "z", corpus_sha256="abc")
    assert r["chunks"] == 6 and not r["partiel"] and [s["series"] for s in r["shards"]] == ["base", "base", "c"]
    with pytest.raises(ValueError):
        merge_shards(dirs + [series_c("cdup", ["seg00"])], tmp_path / "w")   # morceau déjà dans la base
