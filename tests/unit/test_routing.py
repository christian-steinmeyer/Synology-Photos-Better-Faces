import sqlite3

import pytest

from synopticon.eval import routing


@pytest.mark.parametrize("route", ["cluster", "nearest_person"])
def test_read_only_holdout_masks_photo_tags(db_helpers, tmp_settings, monkeypatch, route):
    if route == "nearest_person":
        # Singleton clusters force the real nearest-person fallback.
        import numpy as np
        monkeypatch.setattr(routing.crossref, "_cluster_labels",
                            lambda indices, *_: np.arange(len(indices)))
        tmp_settings.crossref.nearest_person_sim = 0.7
    h = db_helpers
    for pid, vec in enumerate(([1., 0.], [0., 1.]), 1):
        h.insert_person("personal", pid, f"P{pid}")
        for i in range(5):
            photo = 10 * pid + i
            h.insert_photo("personal", photo)
            fid = h.insert_face("personal", photo, 100, 100, 200, 200)
            h.insert_embedding(fid, "arcface", vec)
            h.insert_person_photo("personal", pid, photo)
            h.insert_syno_face("personal", photo, photo, pid, (0.1, 0.1, 0.3, 0.3))
    h.conn.execute("UPDATE faces SET det_score=0.95")
    h.commit()
    report = routing.read_snapshot(tmp_settings, 0.2, 42, [0.9], {"sample": list(range(1, 6))})
    assert report["by_cohort"]["sample"]["masked"] == 1
    assert report["overall"]["masked"] == 2
    assert report["by_detector"]["scrfd"]["routes"][route]["curve"][0] == {
        "floor": 0.9, "selected": 2, "correct": 2, "precision": 1, "coverage": 1,
    }
    assert report["overall"]["reasons"] == {"review_uncalibrated": 2}
    assert h.conn.execute("SELECT COUNT(*) FROM person_photos").fetchone()[0] == 10
    assert h.conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0] == 0


def test_missing_snapshot_is_not_created(tmp_settings):
    with pytest.raises(sqlite3.OperationalError):
        routing.read_snapshot(tmp_settings, 0.2, 42, [0.9])
    assert not tmp_settings.storage.db_path.exists()


def test_source_is_independent_of_kind_and_detector():
    def decision(pid, nearest=False, score=0.8):
        payload = {"space": "personal", "person_id": pid}
        if nearest:
            payload["nearest_person"] = {"margin": 0.2}
        proposal = {"kind": "low_confidence", "confidence": 0.9, "payload": payload}
        return routing._decision(
            {"space": "personal", "detector": "merged"}, score, proposal if pid else None,
            ("personal", 1), {("personal", 1), ("personal", 2)},
        )

    rows = [decision(1), decision(2, True), decision(1, True), decision(None),
            decision(1, score=0.3), decision(3)]
    report = routing._metrics(rows, [0.9, 0.91])
    assert report["reasons"] == {"review_uncalibrated": 3, "review_no_proposal": 1,
                                 "skip_detector_score": 1, "skip_unresolved_target": 1}
    cluster = report["routes"]["cluster"]["curve"]
    nearest = report["routes"]["nearest_person"]["curve"]
    assert cluster[0]["precision"] == 1
    assert cluster[0]["coverage"] == 1 / 6
    assert nearest[0]["precision"] == 0.5
    assert nearest[0]["coverage"] == 2 / 6
    assert nearest[1]["precision"] is None
    assert nearest[1]["coverage"] == 0


def test_cli_empty_snapshot(db_helpers, tmp_settings, monkeypatch):
    import json
    from typer.testing import CliRunner
    from synopticon import cli

    monkeypatch.setattr(cli, "_settings", lambda: tmp_settings)
    result = CliRunner().invoke(cli.app, ["eval", "routing", "--floor", "0.8", "--floor", "0.9"])
    assert result.exit_code == 0, result.exception
    report = json.loads(result.stdout)
    assert report["overall"]["masked"] == 0
    curve = report["overall"]["routes"]["cluster"]["curve"]
    assert [entry["floor"] for entry in curve] == [0.8, 0.9]
    assert curve[0]["coverage"] is None
