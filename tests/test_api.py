def test_exhaustive_search_returns_all(db_path):
    from karolin import api
    r = api.search_witnesses(sovereign="louis7", exhaustive=True)
    assert r["exhaustive"] and r["returned"] == r["total"] > 0


def test_unknown_witness_explicit(db_path):
    from karolin import api
    assert api.get_witness("INEXISTANT-0")["status"] == "absent_de_la_memoire"


def test_dossier_has_images_with_master_coordinates(db_path):
    from karolin import api
    d = api.get_witness("K-1-7-1")
    assert d["images"] and all(i["width"] and i["height"] for i in d["images"])


def test_fts_query_is_sanitised(db_path):
    from karolin import api
    api.search_witnesses(query='monogramme" OR (DROP')  # ne doit pas lever d'erreur de syntaxe FTS


def test_missing_visual_index_is_reported(db_path, tmp_path, monkeypatch):
    from karolin import api
    monkeypatch.setattr(api, "INDEX_DIR", tmp_path)
    api._load_index.cache_clear()
    assert api.similar_images("K-1-7-1/recto", "absent")["status"] == "indisponible"
