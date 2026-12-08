from karolin.compute.preflight import quota_ok

API = {"used_h": 4.55, "total_h": 6.0, "remaining_h": 1.45}


def test_api_remaining_suffices():
    assert quota_ok(API, 1.0, {}, gpu=True)[0]


def test_declared_total_needs_checkpoints():
    assert not quota_ok(API, 3.0, {}, gpu=True, declared_total_h=30)[0]
    assert not quota_ok(API, 3.0, {"resumable": True, "checkpoint_minutes": 60}, gpu=True, declared_total_h=30)[0]
    ok, m = quota_ok(API, 3.0, {"resumable": True, "checkpoint_minutes": 20}, gpu=True, declared_total_h=30)
    assert ok and "déclaré" in m


def test_declared_total_still_bounded():
    assert not quota_ok(API, 21.0, {"resumable": True, "checkpoint_minutes": 20}, gpu=True, declared_total_h=30)[0]


def test_tpu_never_uses_declared_gpu_total():
    tpu = {"used_h": 19.0, "total_h": 20.0, "remaining_h": 1.0}
    assert not quota_ok(tpu, 3.0, {"resumable": True, "checkpoint_minutes": 20}, gpu=False, declared_total_h=30)[0]
