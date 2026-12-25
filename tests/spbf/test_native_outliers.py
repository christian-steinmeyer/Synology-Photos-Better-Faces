import sqlite3
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from spbf import native_outliers as outliers, native_review as review
from synopticon.config import Settings


@pytest.fixture
def library(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE photos(space, id, width, height, deleted);
        CREATE TABLE faces(face_id, space, photo_id, x, y, w, h, detector, det_score);
        CREATE TABLE embeddings(face_id, model, model_version, variant, dim, vec);
        CREATE TABLE persons(space, id, name, deleted);
        CREATE TABLE syno_faces(space, syno_face_id, photo_id, person_id, x1, y1, x2, y2);
        CREATE TABLE person_photos(space, photo_id, person_id);
        CREATE TABLE cluster_runs(run_id, params_json DEFAULT '{}');
        CREATE TABLE clusters(run_id, cluster_id, size, cohesion, map_space, mapped_person_id);
        CREATE TABLE cluster_members(run_id, cluster_id, face_id);
        CREATE TABLE review_queue(item_id, kind, payload_json, status, run_id);
        CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts, action, api,
                               params_json, response_json, success, review_item_id);
        INSERT INTO cluster_runs(run_id) VALUES (1), (2);
        INSERT INTO clusters VALUES (2,0,4,.85,NULL,NULL), (2,1,20,.85,'personal',7);
    """)
    photos, people, calls = {}, {}, []
    for space, offset in (("personal", 0), ("shared", 12)):
        conn.execute("INSERT INTO persons VALUES (?,7,'Alice',0)", (space,))
        people[space, 7] = SimpleNamespace(id=7, name="Alice", space=space, item_count=12)
        for photo in range(1, 13):
            fid = photo + offset
            conn.execute("INSERT INTO photos VALUES (?,?,100,100,0)", (space, photo))
            conn.execute("INSERT INTO faces VALUES (?,?,?,10,20,20,20,'scrfd',.99)",
                         (fid, space, photo))
            conn.execute("INSERT INTO syno_faces VALUES (?,?,?,7,.1,.2,.3,.4)",
                         (space, photo+100, photo))
            cid = int(photo > 2)
            conn.execute("INSERT INTO cluster_members VALUES (2,?,?)", (cid, fid))
            conn.execute("INSERT INTO embeddings VALUES (?,'test','1','orig',2,?)",
                         (fid, struct.pack('ff', cid, 1-cid)))
            photos[space, photo] = SimpleNamespace(
                face_id=100+photo, person_id=7, name="Alice",
                bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))

    class Client:
        def api_name(self, space, suffix):
            return space

        def version_for(self, api, version):
            return version

        def call(self, space, method, **kwargs):
            assert method == "separate" and kwargs["name"] == ""
            calls.append(kwargs)
            pid = kwargs.get("target_id")
            if pid is None:
                pid = 900 + len(people)
                people[space, pid] = SimpleNamespace(id=pid, space=space, name="")
            face = photos[space, kwargs["face_id"][0]-100]
            face.person_id, face.name = pid, ""
            people[space, 7].item_count -= 1
            return {}

    monkeypatch.setattr(review.foto, "list_item_faces", lambda c, s, p: [photos[s,p]])
    monkeypatch.setattr(review.foto, "get_person", lambda c, s, p: people[s,p])
    settings = Settings()
    policy = review.Policy(write=True, outlier_review=True)

    def run(space="personal", **changes):
        return review.process(conn, Client(), space, replace(policy, **changes), settings)

    return SimpleNamespace(conn=conn, photos=photos, people=people, calls=calls, run=run,
                           settings=settings, policy=policy)


@pytest.mark.parametrize("sql", [
    "UPDATE persons SET deleted=1",
    "UPDATE faces SET det_score=.94",
    "DELETE FROM cluster_members WHERE face_id=14",
    "UPDATE clusters SET cohesion=.1",
    "UPDATE clusters SET map_space='personal', mapped_person_id=7",
    "INSERT INTO cluster_runs(run_id) VALUES (3)",
    "DELETE FROM syno_faces WHERE photo_id<=2",
    "UPDATE embeddings SET vec=(SELECT vec FROM embeddings WHERE face_id=3)",
    "DELETE FROM syno_faces WHERE photo_id>10",
    """INSERT INTO review_queue(item_id,kind,payload_json,status) SELECT face_id,'reassign',
       json_object('space',space,'face_id',face_id),'pending' FROM faces""",
])
def test_each_veto(library, sql):
    library.conn.execute(sql)
    stats = library.run()
    assert stats["failed"] == stats["face_writes"] == 0
    assert not library.calls


def test_preview_budget_and_group_reuse(library):
    lib = library
    first, second = review.preview(lib.conn, "personal", review.Policy(), lib.settings)["faces"]
    assert first["source"] == {"person_id": 7, "face_id": 101}
    assert first["target"] == second["target"]
    assert first["blocked_by"] == ["SPBF_WRITE_ENABLED", "SPBF_OUTLIER_REVIEW_ENABLED"]
    assert lib.run(write=False)["face_writes"] == lib.run(outlier_review=False)["face_writes"] == 0
    assert lib.run(max_writes=1)["face_writes"] == 1
    group = lib.photos["personal", 1].person_id
    assert "target_id" not in lib.calls[0]
    assert lib.run()["face_writes"] == 1
    assert lib.calls[1]["target_id"] == group
    assert lib.run("shared")["unknown_groups"] == 1
    assert lib.photos["shared", 1].person_id != group
    lib.photos["personal", 1].person_id = 7
    lib.photos["personal", 1].name = "Alice"
    lib.people["personal", 7].item_count = 12
    assert lib.run()["face_writes"] == 0
    assert len(lib.calls) == 4
    assert not lib.conn.execute("SELECT * FROM review_queue").fetchall()


@pytest.mark.parametrize("change", ["name", "person_id", "face_id", "bbox", "count"])
def test_stale_source(library, change):
    for photo in (1, 2):
        face = library.photos["personal", photo]
        if change == "bbox":
            face.bbox.as_tuple = lambda: (.5,.5,.7,.7)
        elif change == "count":
            library.people["personal", 7].item_count = 10
        else:
            setattr(face, change, 999)
    assert library.run()["skipped"] == 2
    assert not library.calls


def test_no_overflow_or_named_group_reuse(library):
    assert library.run(max_faces_per_group=1)["face_writes"] == 1
    library.people["personal", library.photos["personal", 1].person_id].name = "Edited"
    assert library.run()["face_writes"] == 0


def test_calibration(library):
    lib = library
    lib.conn.execute("INSERT INTO persons VALUES ('personal',8,'Bob',0)")
    lib.conn.execute("UPDATE syno_faces SET person_id=8 WHERE space='personal' AND photo_id>7")
    metrics = outliers.discover(lib.conn, lib.settings, "personal", lib.policy.outliers, calibrate=True)
    for mode in ("random", "lookalike"):
        assert metrics[mode] == dict(corrupted=1, correct=11, corrupted_moved=0, correct_moved=0)
    assert not lib.calls


def test_reclustering_tracks_members_not_cluster_numbers(library):
    lib = library
    lib.run(max_writes=1)
    group = lib.photos["personal", 1].person_id
    lib.conn.executescript("""
        INSERT INTO cluster_runs(run_id) VALUES (3);
        INSERT INTO clusters SELECT 3,cluster_id+10,size,cohesion,map_space,mapped_person_id
            FROM clusters WHERE run_id=2;
        INSERT INTO cluster_members SELECT 3,cluster_id+10,face_id
            FROM cluster_members WHERE run_id=2 AND face_id<>1;
        UPDATE clusters SET size=3 WHERE run_id=3 AND cluster_id=10;
    """)
    assert lib.run()["face_writes"] == 1
    assert lib.calls[-1]["target_id"] == group


def test_thresholds_and_retention(library, monkeypatch):
    monkeypatch.setenv("SPBF_OUTLIER_MIN_REMAINING", "11")
    assert library.run(outliers=outliers.Thresholds.from_env())["face_writes"] == 1
    monkeypatch.setenv("SPBF_OUTLIER_MIN_DETECTION", "nan")
    with pytest.raises(ValueError):
        review.Policy.from_env()


def test_calibration_counts_both_kinds_of_moves(library):
    lib = library
    lib.conn.execute("INSERT INTO persons VALUES ('personal',8,'Bob',0)")
    lib.conn.execute("UPDATE syno_faces SET person_id=8 WHERE space='personal' AND photo_id=2")
    lib.settings.crossref.min_labeled = 5
    lib.settings.crossref.nearest_person_sim = 1.0
    metrics = outliers.discover(lib.conn, lib.settings, "personal", lib.policy.outliers, calibrate=True)
    for result in metrics.values():
        assert result == dict(corrupted=1, correct=11, corrupted_moved=1, correct_moved=1)
    assert lib.conn.execute("SELECT person_id FROM syno_faces WHERE photo_id=2 AND space='personal'").fetchone()[0] == 8


def test_separate_clusters_stay_separate(library):
    lib = library
    lib.conn.executescript("""
        UPDATE clusters SET size=2 WHERE cluster_id=0;
        INSERT INTO clusters VALUES (2,2,2,.85,NULL,NULL);
        UPDATE cluster_members SET cluster_id=2 WHERE face_id IN (2,14);
    """)
    assert lib.run(outliers=replace(lib.policy.outliers, cluster_size=2))["unknown_groups"] == 2
    assert all("target_id" not in call for call in lib.calls)


def test_cluster_size_floor(library):
    rule = replace(library.policy.outliers, cluster_size=5)
    assert library.run(outliers=rule)["face_writes"] == 0


def test_lost_acknowledgement_never_replays_move(library, monkeypatch):
    lib = library
    original = review._separate_unnamed

    def lost_ack(*args, **kwargs):
        client = args[1]
        call = client.call

        def timeout(*params, **fields):
            call(*params, **fields)
            raise TimeoutError

        monkeypatch.setattr(client, "call", timeout)
        return original(*args, **kwargs)

    monkeypatch.setattr(review, "_separate_unnamed", lost_ack)
    assert lib.run()["failed"] == 1
    assert len(lib.calls) == 1
    monkeypatch.setattr(review, "_separate_unnamed", original)
    assert lib.run()["face_writes"] == 0
    assert len(lib.calls) == 1


def test_calibration_explains_every_face(library):
    import json

    lib = library
    lib.conn.execute("INSERT INTO persons VALUES ('personal',8,'Bob',0)")
    lib.conn.execute("UPDATE syno_faces SET person_id=8 WHERE space='personal' AND photo_id>7")
    diagnostics = {}
    args = lib.conn, lib.settings, "personal", lib.policy.outliers
    metrics = outliers.discover(*args, calibrate=True, diagnostics=diagnostics)
    assert metrics == outliers.discover(*args, calibrate=True)
    assert "Alice" not in json.dumps(diagnostics, allow_nan=False)
    for mode, detail in diagnostics.items():
        rows = detail["faces"]
        assert len(rows) == (8 if mode == "unknown_identity" else 12)
        assert sum(r["corrupted"] for r in rows) == metrics[mode]["corrupted"]
        assert all(r["detection"] == .99 and "retention" in r["reasons"] for r in rows)
        assert all("similarity" in r and "cohesion" in r and "cluster_size" in r for r in rows)
        assert all(r["selected"] == (not r["reasons"]) for r in rows)
    assert not lib.calls


def test_reassignment_and_threshold_failures_are_reported_together():
    import numpy as np

    key = ("personal", 7)
    trace = {1: {}}
    moved = list(outliers._select(
        1, "personal", outliers.Thresholds(), .8, np.array([1, 2]), np.eye(2),
        {1: key, 2: key}, {1: 11, 2: 12}, {key: "Private"}, {1: .6},
        {1: (1, 2, .5, key)}, {1}, trace,
    ))
    assert not moved
    row = trace[1]
    assert set(row["reasons"]) == {
        "reassign_proposed", "retention", "cluster_size", "cohesion", "mapped_to_source", "detection",
    }
    assert row["similarity"] == 0
    assert row["cohesion"] == .5
    assert row["detection"] == .6
    assert row["cluster_size"] == 2
    assert row["remaining_if_moved"] == 1


def test_unknown_identity_hides_all_references_and_keeps_vectors(library, monkeypatch):
    lib = library
    lib.conn.execute("INSERT INTO persons VALUES ('personal',8,'Bob',0)")
    lib.conn.execute("UPDATE syno_faces SET person_id=8 WHERE space='personal' AND photo_id<=2")
    lib.conn.execute("INSERT INTO person_photos VALUES ('personal',99,8)")
    lib.settings.crossref.min_labeled = 5
    original = outliers.crossref._crossref_core
    seen = []
    hidden = ("personal", 8)

    def capture(ids, vectors, partition, tags, settings, meta, photos, **kwargs):
        if hidden not in kwargs["known_persons"]:
            seen.append(True)
            assert hidden not in tags.values()
            assert all(row[:2] != hidden for row in photos)
            assert {1, 2}.issubset(ids)
            injected, = {1, 2}.intersection(tags)
            assert tags[injected] == ("personal", 7)
            assert {1, 2}.intersection(kwargs["syno_face_ids"]) == {injected}
            assert ("personal", 7, injected) in photos
            assert tags[13] == ("shared", 7)
        return original(ids, vectors, partition, tags, settings, meta, photos, **kwargs)

    monkeypatch.setattr(outliers.crossref, "_crossref_core", capture)
    before = lib.conn.total_changes
    diagnostics = {}
    metrics = outliers.discover(lib.conn, lib.settings, "personal", lib.policy.outliers,
                                calibrate=True, diagnostics=diagnostics)
    assert seen == [True]
    assert metrics["unknown_identity"] == dict(corrupted=1, corrupted_moved=1, correct=10, correct_moved=0)
    detail = diagnostics["unknown_identity"]
    assert detail["hidden_identities"] == detail["withheld_controls"] == 1
    assert detail["corrupted_reassign_proposed"] == 0
    assert len(detail["faces"]) == 11
    assert lib.conn.total_changes == before
    assert not lib.calls


def test_unknown_identity_needs_two_people_in_same_space(library):
    diagnostics = {}
    metrics = outliers.discover(library.conn, library.settings, "personal", library.policy.outliers,
                                calibrate=True, diagnostics=diagnostics)
    assert metrics["unknown_identity"]["corrupted"] == 0
    assert diagnostics["unknown_identity"]["status"] == "insufficient_identities"
