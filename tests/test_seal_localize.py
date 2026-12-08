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


def test_compact_keeps_last_line_per_view(tmp_path):
    import json
    from karolin.vision.localize import compact
    p = tmp_path / "loc.jsonl"
    rows = [{"image_id": "a", "status": "erreur"}, {"image_id": "b", "status": "recadrage"},
            {"image_id": "a", "status": "non_localisé"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert compact(p) == 2
    got = [json.loads(l) for l in open(p)]
    assert got == [{"image_id": "a", "status": "non_localisé"}, {"image_id": "b", "status": "recadrage"}]


def test_to_regions_is_idempotent_and_skips_unlocalized(tmp_path):
    import json, sqlite3
    from karolin.vision.localize import to_regions
    p = tmp_path / "loc.jsonl"
    best = {"parent": "A/recto", "box_master": [10, 20, 110, 140], "quad_master": [[10, 20]], "angle_deg": 0.0,
            "ncc": 0.98, "inliers": 900, "stage": "affinée"}
    rows = [{"image_id": "A/sceau", "view": "sceau", "status": "recadrage", "best": best, "version": "loc-v2"},
            {"image_id": "B/sceau", "view": "sceau", "status": "non_localisé", "version": "loc-v2"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE region (id TEXT PRIMARY KEY, image_id, x0, y0, x1, y1, kind, label, derived_image_id,"
                " method, confidence, provenance)")
    assert to_regions(con, p) == 1 and to_regions(con, p) == 1
    (img, x0, y1, conf), = con.execute("SELECT image_id, x0, y1, confidence FROM region")
    assert (img, x0, y1) == ("A/recto", 10, 140) and conf.startswith("sûre")
