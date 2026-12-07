"""Les nombres d'outils MCP et de tests cités dans la documentation sont ceux du code (karolin.docs_sync)."""
import pytest

from karolin import docs_sync


def test_mcp_tools_parsed_from_server():
    tools = docs_sync.mcp_tools()
    assert tools and len(tools) == len(set(tools))
    assert "answer_question" in tools and "verify_proposition" in tools


def test_render_blocks():
    text = "a <!-- auto:outils -->3 outils<!-- /auto:outils --> b <!-- auto:tests -->1 tests<!-- /auto:tests -->"
    out = docs_sync.BLOCK.sub(lambda m: m.group(1) + docs_sync.render(m.group(2), ["x", "y"], 7) + m.group(4), text)
    assert "2 outils" in out and "7 tests" in out


def test_documentation_is_in_sync():
    """Échoue si un bloc généré est périmé : lancer `python -m karolin.docs_sync` puis committer."""
    try:
        n = docs_sync.test_count()
    except RuntimeError as e:                 # collecte impossible (dépendance absente) : on ne conclut pas
        pytest.skip(f"collecte pytest impossible : {e}")
    res = docs_sync.sync(write=False, n_tests=n)
    assert not res["documents_perimes"], f"documentation périmée : {res}"
