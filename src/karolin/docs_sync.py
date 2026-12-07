"""Une seule source de vérité pour les nombres cités dans la documentation (audit du 2026-12-07).

Les registres se contredisaient : 13, 17, 27, 28 ou 29 outils MCP ; 67, 119 ou 136 tests. Désormais ces
nombres ne s'écrivent plus à la main. Ils sont calculés depuis le code et réécrits entre des balises :

  <!-- auto:outils -->29 outils<!-- /auto:outils -->        nombre de fonctions `@server.tool` du serveur MCP
  <!-- auto:tests -->136 tests<!-- /auto:tests -->          nombre de tests collectés par pytest
  <!-- auto:liste_outils -->`a`, `b`…<!-- /auto:liste_outils -->   noms des outils, dans l'ordre du serveur

Les balises sont des commentaires HTML : invisibles au rendu Markdown. Elles ne vont jamais dans un bloc
de code (elles y seraient affichées).

Usage : python -m karolin.docs_sync           # réécrit les blocs
        python -m karolin.docs_sync --check   # code de sortie 1 si un bloc n'est pas à jour
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "integration" / "mcp_server.py"
DOCS = ["ARCHITECTURE.md", "registers/REQUIREMENTS_MATRIX.md", "integration/README.md", "deployment/MODEL_CARD.md",
        "PROJECT_STATE.md"]
BLOCK = re.compile(r"(<!-- auto:(outils|tests|liste_outils) -->)(.*?)(<!-- /auto:\2 -->)", re.S)


def mcp_tools(path: Path = SERVER) -> list[str]:
    """Noms des fonctions décorées par `@server.tool(...)`, dans l'ordre du fichier."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                f = d.func if isinstance(d, ast.Call) else d
                if isinstance(f, ast.Attribute) and f.attr == "tool" and isinstance(f.value, ast.Name) \
                        and f.value.id == "server":
                    names.append(node.name)
    return names


def test_count() -> int:
    """Nombre de tests collectés par pytest (les tests sautés à l'exécution comptent ; une erreur de
    collecte est une erreur : on ne publie pas un nombre faux)."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "tmp_path_retention_policy=none",
                        "-p", "no:cacheprovider", str(ROOT / "tests")], cwd=ROOT, env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-5:]
    for line in reversed(tail):
        m = re.search(r"(\d+) tests? collected", line) or re.search(r"collected (\d+) items?", line)
        if m:
            if re.search(r"\d+ errors?", line):
                raise RuntimeError(f"collecte des tests en erreur : {line}")
            return int(m.group(1))
    raise RuntimeError("nombre de tests introuvable dans la sortie de pytest :\n" + "\n".join(tail))


def render(kind: str, tools: list[str], n_tests: int | None) -> str:
    if kind == "outils":
        return f"{len(tools)} outils"
    if kind == "liste_outils":
        return ", ".join(f"`{t}`" for t in tools)
    return f"{n_tests} tests"


def sync(write: bool = True, n_tests: int | None = None) -> dict:
    tools = mcp_tools()
    need_tests = any("<!-- auto:tests -->" in (ROOT / d).read_text(encoding="utf-8") for d in DOCS if (ROOT / d).exists())
    if need_tests and n_tests is None:
        n_tests = test_count()
    stale = {}
    for d in DOCS:
        p = ROOT / d
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        new = BLOCK.sub(lambda m: m.group(1) + render(m.group(2), tools, n_tests) + m.group(4), text)
        if new != text:
            stale[d] = sum(1 for a, b in zip(BLOCK.findall(text), BLOCK.findall(new)) if a != b)
            if write:
                p.write_text(new, encoding="utf-8")
    return {"outils": len(tools), "tests": n_tests, "documents_modifies" if write else "documents_perimes": stale}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="vérifier sans écrire ; code 1 si un bloc est périmé")
    a = ap.parse_args(argv)
    res = sync(write=not a.check)
    print(res)
    return 1 if a.check and res["documents_perimes"] else 0


if __name__ == "__main__":
    sys.exit(main())
