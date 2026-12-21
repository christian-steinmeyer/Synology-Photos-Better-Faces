import json
import sqlite3

import pytest

from synopticon import headless, headless_routing, native_review


@pytest.fixture
def library(db_helpers, tmp_path, monkeypatch):
    h = db_helpers
    h.insert_person("personal", 42, "A")
    h.insert_person("shared", 43, "B")

    def add(photo, kind="assign", pid=42, score=.9, similarity=.92, **extra):
        h.insert_photo("personal", photo)
        fid = h.insert_face("personal", photo, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [1., 0.])
        h.conn.execute("UPDATE faces SET det_score=? WHERE face_id=?", (score, fid))
        payload = dict(space="personal", face_id=fid, person_id=pid, **extra)
        if kind == "new_person":
            payload = {"face_ids": [fid]}
        h.conn.execute("""INSERT INTO review_queue (kind,payload_json,confidence,created_at)
                          VALUES (?,?,?,0)""", (kind, json.dumps(payload), similarity))
        h.commit()
        return fid

    monkeypatch.setenv("SPBF_WRITE_ENABLED", "true")
    monkeypatch.setenv("SPBF_CALIBRATION_APPROVED", "true")
    monkeypatch.setenv("SPBF_AUTO_ASSIGN_ENABLED", "true")
    monkeypatch.setattr(native_review, "SynoClient", lambda *_: pytest.fail("NAS access"))
    monkeypatch.setattr(native_review.store, "connect", lambda *_: pytest.fail("writable DB"))
    return add


def run(tmp_path, cluster=None, nearest=None):
    floors = dict(cluster=cluster, nearest=nearest)
    headless_routing.preview(tmp_path, "personal", floors, .5, 200)
    return json.loads((tmp_path / "spbf-routing-personal.json").read_text())


def test_independent_sources_and_grouping(library, tmp_path, db_helpers):
    seed = library(1, kind="low_confidence")
    library(2, nearest_person={"margin": .2})
    library(3, kind="new_person")
    result = run(tmp_path)
    assert result["actions"] == {"review": 3}
    assert [e["group_seed_face_id"] for e in result["faces"][:2]] == [seed, seed]
    assert result["reasons"] == {"unvalidated_source": 2, "no_identity": 1}
    faces = run(tmp_path, cluster=.92)["faces"]
    assert [e["action"] for e in faces] == ["assign", "review", "review"]
    assert faces[1]["source"] == "nearest"
    assert faces[0]["detector"] == "scrfd"
    assert faces[0]["det_score"] == .9
    faces = run(tmp_path, cluster=.95, nearest=.9)["faces"]
    assert [e["reason"] for e in faces] == [
        "below_source_floor", "meets_simulated_floor", "no_identity"]
    assert not db_helpers.conn.execute(
        "SELECT name FROM sqlite_master WHERE name LIKE 'spbf_%'").fetchall()
    assert db_helpers.conn.execute(
        "SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0] == 3


def test_skip_before_assignment_or_grouping(library, tmp_path, db_helpers):
    h = db_helpers
    library(1, score=.49)
    library(2, score=None, kind="new_person")
    library(3, pid=43)
    library(4)
    library(5, kind="new_person")
    library(6)
    library(7, kind="reassign")
    h.insert_syno_face("personal", 1, 4, 99, (.1, .1, .3, .3))
    h.insert_syno_face("personal", 2, 5, None, (.1, .1, .3, .3))
    h.insert_person_photo("personal", 42, 6)
    h.commit()
    result = run(tmp_path, cluster=.8)
    assert result["actions"] == {"skip": 6}
    assert result["reasons"] == {"weak_detection": 1, "missing_or_invalid_detection": 1,
                                 "unresolved_person": 1, "existing_annotation": 2,
                                 "person_already_tagged": 1}


def test_cli_is_scoped_and_fails_closed(tmp_path, monkeypatch, library):
    library(1)
    monkeypatch.setenv("SPBF_DATA_DIR", str(tmp_path.parent))
    monkeypatch.setenv("SPBF_ACCOUNTS_JSON", json.dumps({"accounts": [
        dict(id=tmp_path.name, username="user", password_env="USER_PASS", spaces=["personal"])
    ]}))
    monkeypatch.setenv("USER_PASS", "test")
    args = ["routing-preview", tmp_path.name]
    with pytest.raises(SystemExit):
        headless.main([*args, "shared"])
    with pytest.raises(SystemExit):
        headless.main([*args, "personal", "--nearest-floor", "nan"])
    assert headless.main([*args, "personal", "--cluster-floor", ".9"]) == 0
    data = json.loads((tmp_path / "spbf-routing-personal.json").read_text())
    assert data["simulation_only"] and data["actions"] == {"assign": 1}


def test_missing_database_is_not_created(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        run(tmp_path)
    assert not (tmp_path / "synopticon.db").exists()


def test_duplicate_and_interrupted_writes_are_skipped(library, db_helpers, tmp_path):
    library(1)
    fid = library(2)
    h = db_helpers
    h.conn.execute("""INSERT INTO review_queue (kind,payload_json,confidence,created_at)
                      SELECT kind,payload_json,confidence,1 FROM review_queue WHERE item_id=1""")
    native_review._journal(h.conn)
    native_review._note(h.conn, 2, fid, "personal", 2, None, 42, "separating")
    h.commit()
    assert run(tmp_path, cluster=.8)["reasons"] == {
        "duplicate_proposal": 2, "prior_write_attempt": 1}


def test_missing_face_and_stale_photo_do_not_route(library, db_helpers, tmp_path):
    library(1, photo_id=99)
    library(2)
    db_helpers.conn.execute("UPDATE photos SET deleted=1 WHERE id=2")
    db_helpers.commit()
    assert run(tmp_path, cluster=.8)["reasons"] == {
        "photo_mismatch": 1, "unresolved_face": 1}
