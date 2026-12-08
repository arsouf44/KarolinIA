from karolin.compute.preflight import apply_declared_totals


def _q():
    return {"refresh": "x",
            "gpuQuota": {"used_h": 4.58, "total_h": 6.0, "remaining_h": 1.42, "total_source": "api"},
            "tpuQuota": {"used_h": 0.0, "total_h": 20.0, "remaining_h": 20.0, "total_source": "api"}}


def test_api_total_kept_without_declaration():
    assert apply_declared_totals(_q(), env={}) == _q()


def test_declared_gpu_total_replaces_api_total_only():
    out = apply_declared_totals(_q(), env={"KAROLIN_GPU_QUOTA_TOTAL_H": "30"})
    g = out["gpuQuota"]
    assert g["total_h"] == 30.0 and g["remaining_h"] == 25.42 and g["api_total_h"] == 6.0
    assert g["used_h"] == 4.58 and "déclaré" in g["total_source"]
    assert out["tpuQuota"] == _q()["tpuQuota"]
