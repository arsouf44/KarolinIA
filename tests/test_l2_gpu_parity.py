"""La variante GPU de L2 garde le protocole du noyau TPU : fonctions et constantes recopiées à l'identique."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED_FUNCS = ["fold", "find_dir", "chat", "eval_sample", "score", "score_v2", "weighted_offsets", "clean_text",
                "legible", "lr_at"]
SHARED_CONSTS = ["CHAT_OPEN", "CHAT_MID", "SEED", "CPT_SHARE", "LR_CPT", "LR_FLOOR", "ABSTAIN_RE", "LIT_ABSTAIN_RE",
                 "UNANSWERABLE", "REFUSE_RE", "PREMISE_RE", "WEIGHT"]


def _defs(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for name in ([t] if isinstance(t, ast.Name) else getattr(t, "elts", [])):
                    if isinstance(name, ast.Name):
                        consts[name.id] = ast.dump(n.value)
    return funcs, consts


def test_protocol_functions_identical():
    tf, tc = _defs(ROOT / "kaggle/l2_train/l2_train.py")
    gf, gc = _defs(ROOT / "kaggle/l2_gpu/l2_gpu.py")
    for f in SHARED_FUNCS:
        assert tf[f] == gf[f], f"{f} diverge entre TPU et GPU"
    for c in SHARED_CONSTS:
        assert tc[c] == gc[c], f"{c} diverge entre TPU et GPU"


def test_probe_is_generated_from_main_kernel():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mp", ROOT / "kaggle/l2_gpu/make_probe.py")
    mp = importlib.util.module_from_spec(spec); spec.loader.exec_module(mp)
    assert (ROOT / "kaggle/l2_gpu_probe/l2_gpu_probe.py").read_text(encoding="utf-8") == mp.build()
