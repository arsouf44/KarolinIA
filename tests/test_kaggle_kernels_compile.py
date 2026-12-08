"""Tout fichier de code soumis à Kaggle doit compiler tel quel (la sonde L2 GPU v1 a échoué sur une erreur de
syntaxe après 2 h 30 de file : `from __future__` placé après du code)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNELS = sorted(p.parent for p in (ROOT / "kaggle").glob("*/kernel-metadata.json"))


@pytest.mark.parametrize("kdir", KERNELS, ids=[k.name for k in KERNELS])
def test_kernel_code_compiles(kdir):
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    code = kdir / meta["code_file"]
    if code.suffix != ".py":
        pytest.skip("carnet, pas un script")
    compile(code.read_text(encoding="utf-8"), str(code), "exec")
