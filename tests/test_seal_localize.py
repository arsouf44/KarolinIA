"""Localisation d'une vue de détail dans son image entière (karolin.vision.localize)."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from karolin.vision import localize as L  # noqa: E402


def _texture(h, w, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):
        cv2.circle(a, tuple(int(v) for v in rng.integers(0, [w, h])), int(rng.integers(5, 40)),
                   int(rng.integers(0, 255)), -1)
    return cv2.GaussianBlur(a, (3, 3), 0)


def test_crop_found_with_exact_box():
    par = _texture(1200, 900, 0)
    x0, y0, x1, y1 = 500, 700, 800, 1000
    crop = par[y0:y1, x0:x1].copy()
    kc, dc = L.features(crop); kp, dp = L.features(par)
    m = L.match(crop, kc, dc, par, kp, dp)
    assert m["inliers"] >= L.MIN_INLIERS
    q = np.array(m["corners"])
    assert np.abs(q.min(0) - [x0, y0]).max() < 2 and np.abs(q.max(0) - [x1, y1]).max() < 2
    assert abs(m["scale"] - 1) < 0.01 and m["ncc"] > 0.95


def test_unrelated_image_gives_no_box():
    par = _texture(1200, 900, 1)
    crop = _texture(300, 300, 2)
    kc, dc = L.features(crop); kp, dp = L.features(par)
    m = L.match(crop, kc, dc, par, kp, dp)
    assert m is None or m["inliers"] < L.MIN_INLIERS
