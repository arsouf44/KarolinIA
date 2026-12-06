import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    """Mémoire exacte reconstruite depuis l'instantané versionné (reproductibilité)."""
    from karolin.kb.build import build
    p = tmp_path_factory.mktemp("kb") / "karolin.db"
    build(ROOT / "data/sources/karolin_site/2026-12-06", ROOT / "data/manifests/images.jsonl", p)
    os.environ["KAROLIN_DB"] = str(p)
    return p
