import json
import sqlite3

import numpy as np
import pytest
from PIL import Image

from spbf import face_validity as validity


def landmarks():
    return np.array(
        [[160, 160], [240, 160], [200, 200], [170, 240], [230, 240]], dtype=np.float32
    )


def measure(points, **options):
    row = {
        "w": 200,
        "h": 200,
        "x": 100,
        "y": 100,
        "detector": "merged",
        "det_score": 0.85,
        "det_score_secondary": 0.6,
        "landmarks": points.tobytes() if points is not None else None,
    }
    row.update(options)
    return validity._measure(row, validity.Criteria())


def test_roll_and_pose():
    points = landmarks()
    for _ in range(4):
        result = measure(points)
        assert result["category"] == "accepted"
        assert result["eye_ratio"] == pytest.approx(0.4)
        assert result["nose_height"] == pytest.approx(0.5)
        points = (points - 200) @ np.array([[0, 1], [-1, 0]], dtype=np.float32) + 200
    points[2, 0] = 240
    assert measure(points)["reasons"] == ["off_center_nose"]
    points[2, 1] = 150
    assert measure(points)["category"] == "rejected"


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"detector": "scrfd", "det_score_secondary": None}, "no_detector_agreement"),
        ({"det_score_secondary": None}, "weak_secondary"),
        ({"det_score": 0.6}, "weak_primary"),
        ({"landmarks": b"short"}, "missing_landmarks"),
        ({"w": 30}, "small_box"),
    ],
)
def test_uncertain_signals(changes, reason):
    result = measure(landmarks(), **changes)
    assert result["category"] == "questionable"
    assert reason in result["reasons"]


def test_bad_landmarks():
    points = landmarks()
    points[0] = points[1]
    assert measure(points)["category"] == "rejected"
    points[1, 0] = np.nan
    assert measure(points)["category"] == "questionable"
    assert measure(None)["category"] == "questionable"


def test_readonly_validity(tmp_settings, db_helpers):
    h = db_helpers
    h.insert_person("personal", 1, "Private")
    for n in range(1, 10):
        h.insert_photo("personal", n)
        fid = h.insert_face(
            "personal", n, 100, 100, 200, 200, detector="merged" if n < 8 else "scrfd"
        )
        h.insert_embedding(fid, "arcface", [1.0, 0.0] if n < 9 else [-1.0, 0.0])
        if n == 9:
            h.insert_syno_face("personal", 99, n, 1, (0.1, 0.1, 0.3, 0.3))
    h.conn.execute(
        "UPDATE faces SET det_score=.9,landmarks=?", (landmarks().tobytes(),)
    )
    h.conn.execute("UPDATE faces SET det_score_secondary=.8 WHERE detector='merged'")
    h.commit()
    folder = tmp_settings.storage.crops_dir / "01"
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 20)).save(folder / "1_ctx.jpg")
    with sqlite3.connect(
        tmp_settings.storage.db_path.as_uri() + "?mode=ro", uri=True
    ) as conn:
        conn.row_factory = sqlite3.Row
        relaxed = validity.calibrate(
            conn, tmp_settings, "personal", allow_single_detector=True
        )
        assert relaxed["after"]["unnamed_groups"] == 1
        assert relaxed["known_excluded"] == 0
        assert (
            validity.calibrate(conn, tmp_settings, "shared")["after"]["input_faces"]
            == 0
        )
        assert (
            validity.calibrate(conn, tmp_settings, "personal", min_pixels=201)["after"][
                "input_faces"
            ]
            == 0
        )
        result = validity.calibrate(conn, tmp_settings, "personal")
        assert conn.total_changes == 0
    assert result["parameters"]["min_photos"] == 8
    assert result["before"]["unnamed_faces"] == 8
    assert result["after"]["input_faces"] == 7
    assert result["after"]["unnamed_faces"] == 0
    assert result["known_excluded"] == 1
    assert result["detectors"]["scrfd"]["categories"]["questionable"] == 2
    assert "Private" not in json.dumps(result, allow_nan=False)
    path = tmp_settings.storage.data_dir / "spbf-validity-personal.html"
    html = path.read_text()
    assert "Private" not in html and "data:image/jpeg;base64," in html
    assert "no detector agreement" in html and "Nose offset 0.000" in html
    assert not path.stat().st_mode & 0o077
