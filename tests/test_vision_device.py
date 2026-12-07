"""Pertes de l'adaptateur visuel : aucun tenseur créé hors de l'appareil des entrées.

Le lancement E2b (2026-12-07) a échoué sur GPU : la cible d'InfoNCE était créée sur CPU. Le test
fumée CPU ne pouvait pas le voir. L'appareil « meta » le révèle sans GPU : toute opération qui
mêle un tenseur meta et un tenseur CPU lève une erreur.
"""
import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from karolin.vision import adapter as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CREATORS = {"arange", "tensor", "zeros", "ones", "full", "empty", "randn", "rand", "eye", "linspace"}


def test_instance_infonce_stays_on_input_device():
    e = torch.randn(6, 8, device="meta")
    pa = torch.tensor([0, 1, 2], device="meta")
    pb = torch.tensor([3, 4, 5], device="meta")
    out = A.instance_infonce(e, pa, pb, 0.07)
    assert out.device.type == "meta"


@pytest.mark.parametrize("path", ["src/karolin/vision/adapter.py", "kaggle/e2b_lora/e2b_lora.py"])
def test_no_device_less_tensor_creation_in_losses_and_loop(path):
    """Dans les pertes et la boucle d'entraînement, chaque torch.<création> porte device= ou est suivi de .to()."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    parents = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                and node.func.attr in CREATORS):
            continue
        if any(k.arg == "device" for k in node.keywords):
            continue
        par = parents.get(node)
        if isinstance(par, ast.Attribute) and par.attr == "to":          # torch.tensor(...).to(DEV)
            continue
        fn = par
        while fn is not None and not isinstance(fn, ast.FunctionDef):
            fn = parents.get(fn)
        # hors des pertes (appelées sur GPU) et de la boucle principale, la création CPU est voulue
        if fn is not None and (fn.name in {"supcon_grouped", "temporal_soft", "instance_infonce"} or
                               (path.startswith("kaggle") and fn.name == "main")):
            bad.append(f"{path}:{node.lineno} torch.{node.func.attr} sans device=")
    assert not bad, bad
