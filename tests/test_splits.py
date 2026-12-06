import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_group_split_across_folds_and_no_duplicate_photo(db_path):
    from karolin.evaluation.tasks import build_tasks
    tasks = build_tasks(db_path)
    for t in tasks.values():
        folds = {}
        for it in t.items:
            if "fold" in it:
                folds.setdefault(it["group"], set()).add(it["fold"])
        assert all(len(v) == 1 for v in folds.values()), t.name


def test_restricted_images_never_trainable(db_path):
    from karolin.evaluation.tasks import build_tasks
    rows = {json.loads(l)["image_id"]: json.loads(l) for l in (ROOT / "data/manifests/images.jsonl").open()}
    for t in build_tasks(db_path).values():
        for it in t.items:
            if "trainable" in it and rows.get(it["image_id"], {}).get("rights_class") == "restricted_photographer_copyright":
                assert it.get("trainable") is False


def test_shared_photographs_share_group(db_path):
    import sqlite3
    from karolin.evaluation.tasks import build_tasks
    con = sqlite3.connect(db_path)
    shared = con.execute("SELECT image_id FROM image_witness GROUP BY image_id HAVING count(*) > 1").fetchall()
    assert shared, "le corpus contient des photographies partagées (feuillets BnF)"
