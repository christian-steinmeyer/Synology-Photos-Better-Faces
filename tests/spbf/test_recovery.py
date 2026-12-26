import json
import sqlite3

import numpy as np
import pytest
from PIL import Image

from spbf import face_validity, recovery, recovery_feedback

from .test_face_validity import landmarks


def test_size_boundary_and_snapshot(tmp_settings, db_helpers):
    h = db_helpers
    folder = tmp_settings.storage.data_dir
    for n in range(1, 10):
        h.insert_photo("personal", n)
        width = 100 if n <= 3 else 99 if n < 9 else 200
        fid = h.insert_face("personal", n, 100, 100, width, 200, detector="merged")
        h.insert_embedding(fid, "arcface", [1.0, 0.0])
        points = landmarks()
        points[:, 0] = (points[:, 0] - 100) * width / 200 + 100
        h.conn.execute(
            "UPDATE faces SET det_score=.9,det_score_secondary=.8,landmarks=? WHERE face_id=?",
            (points.tobytes(), fid),
        )
        dest = tmp_settings.storage.crops_dir / f"{fid % 256:02x}"
        dest.mkdir(parents=True, exist_ok=True)
        a = np.random.default_rng(n).integers(0, 256, (112, 112), dtype=np.uint8)
        if n == 9:
            a.fill(120)
        Image.fromarray(a).save(dest / f"{fid}.jpg")
    h.commit()
    with sqlite3.connect(
        tmp_settings.storage.db_path.as_uri() + "?mode=ro", uri=True
    ) as conn:
        conn.row_factory = sqlite3.Row
        assert (
            recovery.calibrate(conn, tmp_settings, "shared")["trials"][100]["groups"]
            == 0
        )
        face_validity.calibrate(conn, tmp_settings, "personal")
        rating = [{"size": 9, "label": "person"}]
        path = folder / "spbf-feedback-personal.json"
        path.write_text(
            json.dumps(
                {
                    "account": folder.name,
                    "space": "personal",
                    "before": rating,
                    "after": rating,
                }
            )
        )
        result = recovery.calibrate(
            conn, tmp_settings, "personal", core_sizes=[100, 101]
        )
        assert conn.total_changes == 0
        assert result["trials"][101]["groups"] == 0
        trial = result["trials"][100]
        assert trial["eligible_unknown"] == 3
        assert trial["contributors"] == 6
        assert trial["recovered"] == 1
        assert trial["reference_groups"]["before-1"]["retained"] == 9
        json.dumps(result, allow_nan=False)
        (folder / "spbf-validity-personal.html").write_text("changed")
        assert len(recovery_feedback.references(folder, "personal", {})) == 2
        assert not (folder / "spbf-recovery-personal.html").stat().st_mode & 0o077
        assert not (folder / "spbf-reference-personal.json").stat().st_mode & 0o077


def test_frozen_support_and_distinct_photos():
    records = [{"blocked": None, "pixels": 80, "clean": True} for _ in range(8)]
    records[6]["pixels"] = 30
    neighbors = [[0, 1, 2]] * 8
    neighbors[4] = [3, 5]

    def score(i, j):
        return 0.4 if i == 7 and j != 0 else 0.52

    groups, reasons, _ = recovery._expand(
        [[0, 1, 2]],
        neighbors,
        [0, 1, 2, 3, 4, 0, 6, 7],
        score,
        records,
        9,
        recovery.Rules(min_photos=4),
    )
    assert groups == [[0, 1, 2, 3]]
    assert reasons == {
        4: "no_core_neighbor",
        5: "duplicate_photo",
        6: "weak_support",
        7: "weak_support",
    }


def test_reciprocal_fragments():
    def merge(photos, score):
        return recovery._merge(
            [[0, 1], [2, 3]], [[2], [3], [0], [1]], score, photos, 8, recovery.Rules()
        )

    assert merge(range(4), lambda i, j: 0.52) == [[0, 1, 2, 3]]
    assert merge([0, 1, 2, 0], lambda i, j: 0.52) == [[0, 1], [2, 3]]
    assert merge(range(4), lambda i, j: 0.52 if i == 0 else 0.4) == [[0, 1], [2, 3]]


def test_mismatched_review():
    with pytest.raises(ValueError):
        recovery_feedback._read_groups(
            '<h2 id="before"><article><h3>Group 1 · ', "before", [{"size": 8}]
        )


def test_group_ratings_are_scored_once():
    refs = {
        "before-1": ("person", {1, 2, 3}),
        "before-2": ("noise", {4, 5, 6}),
        "after-1": ("person", {1, 2}),
    }
    result = recovery_feedback.evaluate(refs, [[1, 2, 4], [3, 7, 8]], {}, {})
    assert result["recovered"] == 1
    assert result["unwanted_retained"] == 0
    assert result["reference_groups"]["before-1"]["fragmented"]
    assert result["output_origins"][0] == {"before-1": 2, "before-2": 1}
    assert result["unmatched_outputs"] == 1
