import os
import pathlib
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Mémoire réelle (knowledge/karolin.db, ~2 Go, régénérable, jamais versionnée). Les tests qui en ont besoin
# portent `requires_real_db` et sont sautés proprement quand elle manque (intégration continue, clone neuf).
REAL_DB = ROOT / "knowledge" / "karolin.db"
NO_DB = os.environ.get("KAROLIN_TEST_NO_DB") == "1"


def _hide_real_db() -> None:
    """KAROLIN_TEST_NO_DB=1 : la mémoire réelle est rendue invisible (exists() faux, connexion refusée) pour
    vérifier sur une machine qui l'a que la suite se comporte comme sur une machine qui ne l'a pas."""
    real = os.path.realpath(REAL_DB)

    def hidden(p) -> bool:
        try:
            return os.path.realpath(os.fspath(p)) == real
        except TypeError:
            return False

    exists, is_file, ospe, connect = pathlib.Path.exists, pathlib.Path.is_file, os.path.exists, sqlite3.connect
    pathlib.Path.exists = lambda self, *a, **k: False if hidden(self) else exists(self, *a, **k)
    pathlib.Path.is_file = lambda self, *a, **k: False if hidden(self) else is_file(self, *a, **k)
    os.path.exists = lambda p: False if hidden(p) else ospe(p)

    def guarded_connect(db, *a, **k):
        if isinstance(db, (str, pathlib.PurePath)) and hidden(db):
            raise sqlite3.OperationalError("mémoire réelle masquée (KAROLIN_TEST_NO_DB=1)")
        return connect(db, *a, **k)
    sqlite3.connect = guarded_connect


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_real_db: test qui lit knowledge/karolin.db (sauté si absente)")
    if NO_DB:
        _hide_real_db()


def pytest_collection_modifyitems(config, items):
    if NO_DB or not REAL_DB.exists():
        skip = pytest.mark.skip(reason="mémoire réelle knowledge/karolin.db absente (python3 -m karolin.kb.build)")
        for item in items:
            if "requires_real_db" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    """Mémoire exacte reconstruite depuis l'instantané versionné (reproductibilité ; disponible partout)."""
    from karolin.kb.build import build
    p = tmp_path_factory.mktemp("kb") / "karolin.db"
    build(ROOT / "data/sources/karolin_site/2026-12-06", ROOT / "data/manifests/images.jsonl", p)
    os.environ["KAROLIN_DB"] = str(p)
    return p
