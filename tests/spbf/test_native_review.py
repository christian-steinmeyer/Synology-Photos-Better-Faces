from types import SimpleNamespace
import pytest
from spbf.native_review import Policy, _iou, _clip_bbox, _mode, _apply_unknown_face

def test_requires_calibration(monkeypatch):
    monkeypatch.setenv("SPBF_AUTO_ASSIGN_ENABLED", "true")
    monkeypatch.setenv("SPBF_CALIBRATION_APPROVED", "false")
    with pytest.raises(ValueError, match="calibration"):
        Policy.from_env()

def test_invalid_boolean(monkeypatch):
    monkeypatch.setenv("SPBF_WRITE_ENABLED", "maybe")
    with pytest.raises(ValueError, match="true or false"):
        Policy.from_env()

def test_bbox():
    assert _iou((.2,.2,.4,.4),(.2,.2,.4,.4)) == pytest.approx(1)
    assert _iou((.2,.2,.4,.4),(.6,.6,.8,.8)) == 0
    assert _clip_bbox((0,0,3,1)) == (0,0,1,1)
    assert _clip_bbox((1.2,.2,1.4,.4)) is None
    assert _clip_bbox((float("nan"),.2,.4,.4)) is None

def test_assignment_gate():
    row={"kind":"assign","confidence":0.95,
         "payload_json": '{"space":"personal","detector":"scrfd"}'}
    assert _mode(row,Policy(auto_assign=False,calibrated=True)) is None
    assert _mode(row,Policy(auto_assign=True,calibrated=False)) is None
    assert _mode(row,Policy(auto_assign=True,calibrated=True)) is None
    assert _mode(row,Policy(auto_assign=True, calibrated=True,
                            assignment_floors={"personal:cluster:scrfd": .9})) == "auto_assign"

def test_does_not_overwrite_existing_annotation(monkeypatch):
    from spbf import native_review as nr
    face=SimpleNamespace(face_id=7,person_id=123,name="Alice",bbox=SimpleNamespace(as_tuple=lambda:(.1,.1,.3,.3)))
    monkeypatch.setattr(nr.foto,"list_item_faces",lambda *a:[face])
    class Conn:
        def execute(self,*a):
            return SimpleNamespace(fetchone=lambda:None)
    with pytest.raises(RuntimeError,match="non-staged"):
        _apply_unknown_face(Conn(),object(),5,7,"personal",99,(.1,.1,.3,.3),None,10)

def test_native_unnamed_group_and_retry(monkeypatch):
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts INT, action TEXT, api TEXT, params_json TEXT, response_json TEXT, success INT, review_item_id INT)")
    nr._journal(conn)
    photos = {}
    calls = []

    class StubClient:
        def api_name(self, space, suffix):
            return "SYNO.Foto." + suffix
        def version_for(self, api, version):
            return version
        def call(self, api, method, **kwargs):
            calls.append((method, kwargs))
            if method == "add_face":
                item = kwargs["id_item"]
                entry = kwargs["face"][0]
                photos[item] = SimpleNamespace(
                    face_id=77 + len(photos), person_id=entry["person_id"], name="",
                    bbox=SimpleNamespace(as_tuple=lambda:(.1,.2,.3,.4))
                )
                return {"list":[{"face_id":photos[item].face_id}]}
            if method == "separate":
                face = next(f for f in photos.values() if f.face_id == kwargs["face_id"][0])
                face.person_id = kwargs.get("target_id", 901)
                face.name = ""
                return {"id": face.person_id, "name": ""}
            raise AssertionError(method)

    client = StubClient()
    monkeypatch.setattr(nr.foto, "list_item_faces", lambda c, sp, pid: [photos[pid]] if pid in photos else [])
    bbox = (.1,.2,.3,.4)
    group = nr._apply_unknown_face(conn, client, 1, 50, "personal", 100, bbox, None, 5)
    assert group == 901
    assert [m for m, _ in calls] == ["add_face", "separate"]
    saved = conn.execute("SELECT state, person_id FROM spbf_native_journal").fetchone()
    assert tuple(saved) == ("complete", 901)

    # Rerun must not write the same face again.
    nr._apply_unknown_face(conn, client, 1, 50, "personal", 100, bbox, group, 5)
    assert len(calls) == 2

    # A second photo is added directly to the newly created unnamed group.
    nr._apply_unknown_face(conn, client, 1, 51, "personal", 101, bbox, group, 5)
    assert [m for m, _ in calls] == ["add_face", "separate", "add_face"]
    assert calls[-1][1]["face"][0]["person_id"] == 901


def test_recovery_after_successful_add_before_ack(monkeypatch):
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts INT, action TEXT, api TEXT, params_json TEXT, response_json TEXT, success INT, review_item_id INT)")
    nr._journal(conn)
    face = SimpleNamespace(face_id=44, person_id=5, name="",
                           bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))
    monkeypatch.setattr(nr.foto, "list_item_faces", lambda *a: [face])
    nr._note(conn, 7, 60, "personal", 200, None, 5, "intent")

    class Client:
        def api_name(self, space, suffix):
            return "SYNO.Foto." + suffix
        def version_for(self, api, version):
            return version
        def call(self, api, method, **kwargs):
            assert method == "separate"
            face.person_id = 902
            return {"id": 902, "name": ""}
    new_id = nr._apply_unknown_face(conn, Client(), 7, 60, "personal", 200,
                                     (.1,.2,.3,.4), None, 5)
    assert new_id == 902
    assert conn.execute("SELECT state FROM spbf_native_journal").fetchone()[0] == "complete"


def _recovery_case(monkeypatch, state, staged_on, face_person, staging):
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts INT, action TEXT, api TEXT, params_json TEXT, response_json TEXT, success INT, review_item_id INT)")
    nr._journal(conn)
    nr._note(conn, 7, 60, "personal", 200, 44, staged_on, state)
    face = SimpleNamespace(face_id=44, person_id=face_person, name="",
                           bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))
    monkeypatch.setattr(nr.foto, "list_item_faces", lambda *a: [face])
    calls = []

    class Client:
        def api_name(self, space, suffix):
            return "SYNO.Foto." + suffix
        def version_for(self, api, version):
            return version
        def call(self, api, method, **kwargs):
            calls.append(method)
            face.person_id = 901
            return {}

    def run():
        return nr._apply_unknown_face(conn, Client(), 7, 60, "personal", 200,
                                      (.1,.2,.3,.4), None, staging)
    return conn, calls, run


def _saved_groups(conn):
    return [tuple(r) for r in conn.execute("SELECT space, person_id FROM spbf_native_groups")]


def test_staged_face_recovered_after_staging_person_changes(monkeypatch):
    conn, calls, run = _recovery_case(monkeypatch, "added", staged_on=5, face_person=5, staging=6)
    assert run() == 901
    assert calls == ["separate"]
    assert _saved_groups(conn) == [("personal", 901)]


def test_interrupted_separate_keeps_its_new_group(monkeypatch):
    conn, calls, run = _recovery_case(monkeypatch, "separating", staged_on=5, face_person=902, staging=6)
    assert run() == 902
    assert calls == []
    assert _saved_groups(conn) == [("personal", 902)]


def test_staged_face_moved_by_someone_else_needs_review(monkeypatch):
    conn, calls, run = _recovery_case(monkeypatch, "added", staged_on=5, face_person=777, staging=5)
    with pytest.raises(RuntimeError, match="non-staged"):
        run()
    assert calls == []


def test_unassigned_face_is_not_taken_for_staged_without_staging(monkeypatch):
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    nr._journal(conn)
    nr._note(conn, 1, 11, "personal", 101, None, 91, "intent")
    face = SimpleNamespace(face_id=44, person_id=None, name="",
                           bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))
    monkeypatch.setattr(nr.foto, "list_item_faces", lambda *a: [face])
    with pytest.raises(RuntimeError, match="non-staged"):
        nr._apply_unknown_face(conn, object(), 1, 11, "personal", 101, (.1,.2,.3,.4), 91, None)


def test_cluster_resolved_from_a_surviving_exemplar():
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE photos (id INTEGER, space TEXT, width INTEGER, height INTEGER, deleted INTEGER)")
    conn.execute("CREATE TABLE faces (face_id INTEGER, space TEXT, photo_id INTEGER, x REAL, y REAL, w REAL, h REAL)")
    conn.execute("CREATE TABLE cluster_members (run_id INTEGER, cluster_id INTEGER, face_id INTEGER)")
    conn.execute("INSERT INTO photos VALUES (1, 'personal', 1000, 1000, 0)")
    for fid in (2, 3, 4):  # exemplar 1 was re-extracted away, with its membership
        conn.execute("INSERT INTO faces VALUES (?, 'personal', 1, 100, 100, 100, 100)", (fid,))
        conn.execute("INSERT INTO cluster_members VALUES (7, 3, ?)", (fid,))
    faces = nr._source_faces(conn, {"face_ids": [1, 2]}, "new_person", 7)
    assert [f[0] for f in faces] == [2, 3, 4]


def test_edge_detections_are_clipped_not_fatal():
    import sqlite3
    from spbf import native_review as nr
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE photos (id INTEGER, space TEXT, width INTEGER, height INTEGER, deleted INTEGER)")
    conn.execute("CREATE TABLE faces (face_id INTEGER, space TEXT, photo_id INTEGER, x REAL, y REAL, w REAL, h REAL)")
    conn.execute("INSERT INTO photos VALUES (1, 'personal', 1000, 500, 0)")
    conn.executemany("INSERT INTO faces VALUES (?, 'personal', 1, ?, ?, ?, ?)", [
        (1, -50, 400, 200, 200),
        (2, 1200, 100, 100, 100),
        (3, 100, 100, 100, 100),
    ])
    faces = nr._source_faces(conn, {"face_ids": [1, 2, 3]}, "new_person", None)
    assert [(f[0], f[3]) for f in faces] == [(1, (0.0, 0.8, 0.15, 1.0)), (3, (0.1, 0.2, 0.2, 0.4))]


def _queue_db():
    import sqlite3
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE review_queue (
        item_id INTEGER PRIMARY KEY, kind TEXT, status TEXT, payload_json TEXT,
        confidence REAL, run_id INTEGER, decided_at INTEGER
    )""")
    return conn


def test_multispace_group_completion_and_ids(monkeypatch):
    from spbf import native_review as nr
    monkeypatch.setattr(nr.foto, "get_person", lambda c, sp, pid: SimpleNamespace(id=pid, name=""))
    conn = _queue_db()
    conn.execute("INSERT INTO review_queue VALUES (1,'new_person','pending','{}',NULL,1,NULL)")
    bbox = (.1, .2, .3, .4)
    faces = [(11, "personal", 101, bbox), (12, "shared", 101, bbox),
             (13, "shared", 102, bbox)]
    monkeypatch.setattr(nr, "_source_faces", lambda *a: faces)
    monkeypatch.setattr(nr, "_staging_person", lambda *a: 5)
    calls = []

    def apply(conn, client, rid, fid, space, photo, bbox, group, staging):
        calls.append((space, fid, group))
        group = group or (91 if space == "personal" else 92)
        nr._save_group(conn, rid, space, group)
        nr._note(conn, rid, fid, space, photo, fid + 100, group, "complete")
        return group

    monkeypatch.setattr(nr, "_apply_unknown_face", apply)
    policy = nr.Policy(write=True, native_review=True, max_faces_per_group=1)
    nr.process(conn, object(), "personal", policy)
    assert conn.execute("SELECT status FROM review_queue").fetchone()[0] == "pending"
    nr.process(conn, object(), "shared", policy)
    assert conn.execute("SELECT status FROM review_queue").fetchone()[0] == "pending"
    nr.process(conn, object(), "shared", policy)
    assert conn.execute("SELECT status FROM review_queue").fetchone()[0] == "applied"
    assert calls == [("personal", 11, None), ("shared", 12, None), ("shared", 13, 92)]
    assert nr._group_person(conn, 1, "personal") == 91
    assert nr._group_person(conn, 1, "shared") == 92


def test_established_group_continues_without_staging(monkeypatch):
    from spbf import native_review as nr
    monkeypatch.setattr(nr.foto, "get_person", lambda c, sp, pid: SimpleNamespace(id=pid, name=""))
    conn = _queue_db()
    conn.execute("INSERT INTO review_queue VALUES (1,'new_person','pending','{}',NULL,1,NULL)")
    nr._journal(conn)
    nr._save_group(conn, 1, "personal", 91)
    monkeypatch.setattr(nr, "_source_faces",
                        lambda *a: [(11, "personal", 101, (.1,.2,.3,.4))])

    def no_staging(*a):
        raise ValueError("No unnamed staging person in personal")

    def apply(conn, client, rid, fid, space, photo, bbox, group, staging):
        assert (group, staging) == (91, None)
        nr._note(conn, rid, fid, space, photo, 111, group, "complete")
        return group

    monkeypatch.setattr(nr, "_staging_person", no_staging)
    monkeypatch.setattr(nr, "_apply_unknown_face", apply)
    stats = nr.process(conn, object(), "personal", nr.Policy(write=True, native_review=True))
    assert (stats["failed"], stats["unknown_groups"]) == (0, 1)


def test_persistent_failures_do_not_starve_queue(monkeypatch):
    import json
    from spbf import native_review as nr
    conn = _queue_db()
    for i in range(1, 5):
        payload = json.dumps({"face_id": i, "space": "personal"})
        conn.execute("INSERT INTO review_queue VALUES (?, 'low_confidence','pending',?,.1,1,NULL)",
                     (i, payload))
    monkeypatch.setattr(nr, "_source_faces",
                        lambda c, p, *a: [(p["face_id"], "personal", 100, (.1,.2,.3,.4))])
    monkeypatch.setattr(nr, "_staging_person", lambda *a: 5)
    monkeypatch.setattr(nr.time, "time", lambda: 10000)
    attempts = []

    def apply(conn, client, rid, fid, space, photo, bbox, group, staging):
        attempts.append(rid)
        if rid < 4:
            raise RuntimeError("persistent conflict")
        nr._note(conn, rid, fid, space, photo, 99, 99, "complete")
        return 99

    monkeypatch.setattr(nr, "_apply_unknown_face", apply)
    policy = nr.Policy(write=True, native_review=True)
    assert nr.process(conn, object(), "personal", policy)["failed"] == 3
    result = nr.process(conn, object(), "personal", policy)
    assert result["failed"] == 0
    assert result["deferred"] == 3
    assert attempts == [1, 2, 3, 4]
    assert conn.execute("SELECT status FROM review_queue WHERE item_id=4").fetchone()[0] == "applied"
    assert conn.execute("SELECT COUNT(*) FROM spbf_native_retry").fetchone()[0] == 3


def test_deferred_row_retried_after_backoff(monkeypatch):
    import json
    from spbf import native_review as nr
    conn = _queue_db()
    payload = json.dumps({"face_id": 1, "space": "personal"})
    conn.execute("INSERT INTO review_queue VALUES (1,'low_confidence','pending',?,.1,1,NULL)",
                 (payload,))
    monkeypatch.setattr(nr, "_source_faces",
                        lambda c, p, *a: [(1, "personal", 100, (.1,.2,.3,.4))])
    monkeypatch.setattr(nr, "_staging_person", lambda *a: 5)
    now = [10000]
    monkeypatch.setattr(nr.time, "time", lambda: now[0])
    outcomes = [RuntimeError("transient"), None]

    def apply(conn, client, rid, fid, space, photo, bbox, group, staging):
        outcome = outcomes.pop(0)
        if outcome:
            raise outcome
        nr._note(conn, rid, fid, space, photo, 99, 99, "complete")
        return 99

    monkeypatch.setattr(nr, "_apply_unknown_face", apply)
    policy = nr.Policy(write=True, native_review=True)
    assert nr.process(conn, object(), "personal", policy)["failed"] == 1
    assert nr.process(conn, object(), "personal", policy)["deferred"] == 1
    now[0] += 3600
    assert nr.process(conn, object(), "personal", policy)["unknown_groups"] == 1
    assert conn.execute("SELECT COUNT(*) FROM spbf_native_retry").fetchone()[0] == 0


def _preview_queue(monkeypatch):
    import json
    from spbf import native_review as nr
    conn = _queue_db()
    conn.execute("CREATE TABLE cluster_runs(run_id INTEGER)")
    for row in [(1, "new_person", {"face_ids": [11, 12, 13]}, None),
                (2, "assign", {"face_id": 21, "space": "personal", "person_id": 42, "detector": "scrfd"}, .95),
                (3, "low_confidence", {"face_id": 31, "space": "personal", "person_id": 43}, .5),
                (4, "new_person", {"face_ids": []}, None),
                (5, "assign", {"face_id": 51, "space": "shared", "person_id": 42}, .95)]:
        rid, kind, payload, confidence = row
        conn.execute("INSERT INTO review_queue VALUES (?,?,'pending',?,?,1,NULL)",
                     (rid, kind, json.dumps(payload), confidence))
    monkeypatch.setattr(nr, "_source_faces", lambda c, p, kind, run: [
        (f, p.get("space", "personal"), 100 + f, (.1, .2, .3, .4))
        for f in p.get("face_ids", [p.get("face_id")])])
    return conn


def _planned(result):
    return [(e["review_id"], e["local_face_id"], e["mode"], e["outcome"]) for e in result["faces"]]


def test_preview_lists_each_face_with_every_switch_off(monkeypatch):
    from spbf import native_review as nr
    conn = _preview_queue(monkeypatch)
    result = nr.preview(conn, "personal", nr.Policy(max_writes=3, assignment_floors={"personal:cluster:scrfd": .9}))
    assert _planned(result) == [
        (1, 11, "unnamed_group", "write"),
        (1, 12, "unnamed_group", "write"),
        (1, 13, "unnamed_group", "write"),
        (4, None, "unnamed_group", "no_surviving_face"),
        (2, 21, "auto_assign", "write_budget"),
        (3, 31, "unnamed_group", "write_budget"),
    ]
    first, auto = result["faces"][0], result["faces"][4]
    assert (first["photo_id"], first["target"]) == (111, {"new_group": True})
    assert first["blocked_by"] == ["SPBF_WRITE_ENABLED", "SPBF_NATIVE_REVIEW_ENABLED"]
    assert (auto["target"], auto["confidence"], auto["auto_assign_eligible"]) == (
        {"person_id": 42}, .95, True)
    assert auto["blocked_by"] == ["SPBF_WRITE_ENABLED", "SPBF_AUTO_ASSIGN_ENABLED",
                                  "SPBF_CALIBRATION_APPROVED"]
    assert result["summary"]["modes"]["unnamed_group"]["outcomes"] == {
        "write": 3, "no_surviving_face": 1, "write_budget": 1}
    assert result["summary"]["groups"] == [
        {"review_id": 1, "target": {"new_group": True}, "outcomes": {"write": 3}},
        {"review_id": 3, "target": {"new_group": True}, "outcomes": {"write_budget": 1}},
    ]


def test_preview_follows_the_switches_that_are_on(monkeypatch):
    from spbf import native_review as nr
    conn = _preview_queue(monkeypatch)
    nr._journal(conn)
    nr._save_group(conn, 1, "personal", 91)
    nr._note(conn, 1, 11, "personal", 111, 7, 91, "complete")
    nr._record_failure(conn, 3, "personal", RuntimeError("conflict"))
    result = nr.preview(conn, "personal", nr.Policy(native_review=True, max_faces_per_group=1))
    assert _planned(result) == [
        (1, 12, "unnamed_group", "write"),
        (1, 13, "unnamed_group", "group_limit"),
        (4, None, "unnamed_group", "no_surviving_face"),
        (2, 21, "unnamed_group", "write"),
        (3, 31, "unnamed_group", "retry_backoff"),
    ]
    assert result["faces"][0]["target"] == {"group_id": 91}
    assert {tuple(e["blocked_by"]) for e in result["faces"]} == {("SPBF_WRITE_ENABLED",)}


def test_preview_budget_goes_first_to_faces_the_switches_allow(monkeypatch):
    from spbf import native_review as nr
    conn = _preview_queue(monkeypatch)
    policy = nr.Policy(write=True, auto_assign=True, calibrated=True, max_writes=1, assignment_floors={"personal:cluster:scrfd": .9})
    planned = _planned(nr.preview(conn, "personal", policy))
    assert (2, 21, "auto_assign", "write") in planned
    assert (1, 11, "unnamed_group", "write") in planned


def test_preview_command_needs_no_nas_session_or_calibration(tmp_path, monkeypatch, tmp_settings, db_helpers):
    import json
    from synopticon import config
    from spbf import native_review as nr
    h = db_helpers
    h.insert_person("personal", 42, "Alice")
    for photo in range(4):
        h.insert_photo("personal", photo)
        fid = h.insert_face("personal", photo, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [1., 0.])
        if photo < 3:
            h.insert_syno_face("personal", fid, photo, 42, (.1,.1,.3,.3))
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()
    for name, value in {"SPBF_WRITE_ENABLED": "false", "SPBF_NATIVE_REVIEW_ENABLED": "false",
                        "SPBF_AUTO_ASSIGN_ENABLED": "true",
                        "SPBF_CALIBRATION_APPROVED": "false"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(config, "load_settings",
                        lambda: tmp_settings)
    monkeypatch.setattr(nr.store, "connect", lambda settings: h.conn)

    def no_client(*a, **k):
        raise AssertionError("preview must not open a NAS session")

    monkeypatch.setenv("SPBF_ASSIGNMENT_FLOORS", '{"personal:cluster:scrfd":0.9}')
    monkeypatch.setattr(nr, "SynoClient", no_client)
    assert nr.main(["preview", "--space", "personal"]) == 0
    saved = json.loads((tmp_path / "spbf-preview-personal.json").read_text())
    auto = next(e for e in saved["faces"] if e["photo_id"] == 3)
    assert (auto["mode"], auto["outcome"]) == ("auto_assign", "write")
    assert auto["blocked_by"] == ["SPBF_WRITE_ENABLED", "SPBF_CALIBRATION_APPROVED"]
    assert not list(tmp_path.glob("*.tmp"))


def test_run_without_write_switch_writes_nothing(monkeypatch):
    from spbf import native_review as nr
    conn = _preview_queue(monkeypatch)

    def no_write(*a, **k):
        raise AssertionError("no write without SPBF_WRITE_ENABLED")

    monkeypatch.setattr(nr, "_apply_unknown_face", no_write)
    monkeypatch.setattr(nr, "_staging_person", no_write)
    stats = nr.process(conn, object(), "personal", nr.Policy(native_review=True))
    assert (stats["proposals"], stats["skipped"], stats["face_writes"]) == (5, 4, 0)


def test_report_omits_retries_of_settled_proposals(tmp_path):
    import json
    from spbf import native_review as nr
    conn = _queue_db()
    conn.execute("CREATE TABLE faces (face_id INTEGER, space TEXT, photo_id INTEGER, "
                 "detector TEXT, det_score REAL)")
    conn.execute("INSERT INTO review_queue VALUES (1,'new_person','pending','{}',NULL,1,NULL)")
    conn.execute("INSERT INTO review_queue VALUES (2,'new_person','applied','{}',NULL,1,NULL)")
    nr._journal(conn)
    for rid in (1, 2, 3):
        nr._record_failure(conn, rid, "personal", RuntimeError("conflict"))
    nr._report(conn, tmp_path)
    issues = json.loads((tmp_path / "spbf-issues.json").read_text())
    deferred = [i["review_id"] for i in issues if i["type"] == "deferred_native_proposal"]
    assert deferred == [1]


def _review_library(monkeypatch):
    """An isolated account with real local queries and an in-memory Photos API."""
    import json
    import struct
    from spbf import native_review as nr

    conn = _queue_db()
    conn.executescript("""
        CREATE TABLE photos(space TEXT, id INT, width INT, height INT, deleted INT);
        CREATE TABLE faces(face_id INT, space TEXT, photo_id INT, x INT, y INT, w INT, h INT);
        CREATE TABLE embeddings(face_id INT, model TEXT, model_version TEXT, variant TEXT,
                                dim INT, vec BLOB);
        CREATE TABLE cluster_members(run_id INT, cluster_id INT, face_id INT);
        CREATE TABLE clusters(run_id INT, cluster_id INT, map_space TEXT, mapped_person_id INT);
        CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts INT, action TEXT, api TEXT,
            params_json TEXT, response_json TEXT, success INT, review_item_id INT);
    """)
    photos, people, adds = {}, {}, []

    def queue(fid, vector=(1, 0), predicted=42, space="personal", mapped=None, kind="assign"):
        payload = dict(face_id=fid, space=space, person_id=predicted, face_ids=[fid])
        conn.execute("INSERT INTO review_queue VALUES (NULL,?,'pending',?,.4,?,NULL)",
                     (kind, json.dumps(payload), fid))
        if conn.execute("SELECT 1 FROM faces WHERE face_id=?", (fid,)).fetchone():
            return
        conn.execute("INSERT INTO photos VALUES (?,?,100,100,0)", (space, fid))
        conn.execute("INSERT INTO faces VALUES (?,?,?,10,20,20,20)", (fid, space, fid))
        conn.execute("INSERT INTO cluster_members VALUES (?,?,?)", (fid, fid, fid))
        conn.execute("INSERT INTO clusters VALUES (?,?,?,?)", (fid, fid, space, mapped or predicted))
        if vector:
            conn.execute("INSERT INTO embeddings VALUES (?,'test','1','orig',2,?)",
                         (fid, struct.pack('ff', *vector)))

    class Client:
        def api_name(self, space, suffix):
            return space

        def version_for(self, api, version):
            return version

        def call(self, api, method, **kwargs):
            if method == "add_face":
                fid = kwargs["id_item"]
                pid = kwargs["face"][0]["person_id"]
                adds.append(pid)
                photos[fid] = SimpleNamespace(face_id=fid, person_id=pid, name="",
                                             bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))
            else:
                assert method == "separate"
                if "target_id" in kwargs:
                    pid = kwargs["target_id"]
                    assert people[pid].name == ""
                else:
                    pid = 901 + len(people)
                    people[pid] = SimpleNamespace(id=pid, name="")
                photo = photos[kwargs["face_id"][0]]
                photo.person_id, photo.name = pid, ""
            return {}

    def lookup(client, space, pid):
        if people[pid] is None:
            raise LookupError(pid)
        return people[pid]

    monkeypatch.setattr(nr, "_staging_person", lambda *args: 5)
    monkeypatch.setattr(nr.foto, "get_person", lookup)
    monkeypatch.setattr(nr.foto, "list_item_faces",
                        lambda c, sp, pid: [photos[pid]] if pid in photos else [])

    def run(space="personal", limit=200):
        return nr.process(conn, Client(), space, Policy(write=True, native_review=True,
                                                        max_faces_per_group=limit))

    return SimpleNamespace(conn=conn, queue=queue, run=run, people=people, adds=adds,
                           photos=photos, client=Client())


def test_review_complete_link_across_runs_and_preview(monkeypatch):
    from spbf import native_review as nr
    lib = _review_library(monkeypatch)
    lib.queue(1)
    lib.queue(2, (.8, .6), kind="low_confidence")
    preview = nr.preview(lib.conn, "personal", Policy(native_review=True))
    assert preview["faces"][1]["target"]["seed_review_id"] == 1
    assert lib.run()["failed"] == 0
    assert lib.adds == [5, 901]
    assert len(lib.people) == 1
    lib.queue(3, (.28, .96))  # close to face 2 only
    lib.queue(4)
    assert lib.run()["failed"] == 0
    assert lib.adds == [5, 901, 5, 901]
    assert lib.run()["face_writes"] == 0


@pytest.mark.parametrize("change", ["named", "missing", "redirected"])
def test_retire_review_group(monkeypatch, change):
    lib = _review_library(monkeypatch)
    lib.queue(1)
    lib.run()
    if change == "missing":
        lib.people[901] = None
    elif change == "named":
        lib.people[901].name = "Named"
    else:
        lib.people[901].id = 777
    lib.queue(2)
    assert lib.run()["failed"] == 0
    lib.people[901] = SimpleNamespace(id=901, name="")
    lib.queue(3)
    lib.run()
    assert lib.adds == [5, 5, 902]


def test_review_isolation_and_group_cap(monkeypatch):
    first = _review_library(monkeypatch)
    first.queue(1)
    first.queue(2)
    first.queue(3)
    first.queue(4, predicted=43)
    first.queue(5, mapped=44)
    first.queue(6, vector=None)
    first.queue(7, space="shared")
    assert first.run(limit=2)["failed"] == 0
    assert first.run("shared")["failed"] == 0
    assert first.adds == [5, 901, 5, 5, 5, 5, 5]
    second = _review_library(monkeypatch)
    second.queue(1)
    second.run()
    assert second.adds == [5]


def test_new_person_stays_proposal_scoped_and_face_is_not_reused(monkeypatch):
    lib = _review_library(monkeypatch)
    lib.queue(1, kind="new_person")
    lib.queue(2, kind="new_person")
    lib.queue(3)
    lib.queue(3, predicted=43)
    assert lib.run()["failed"] == 1
    assert lib.adds == [5, 5, 5]
    assert len(lib.people) == 3


def test_interrupted_direct_add_never_separates_named_face(monkeypatch):
    from spbf import native_review as nr

    lib = _review_library(monkeypatch)
    lib.queue(1)
    lib.run()
    lib.queue(2)
    original = nr._add_face

    def timeout(*args):
        original(*args)
        raise TimeoutError

    monkeypatch.setattr(nr, "_add_face", timeout)
    assert lib.run()["failed"] == 1
    monkeypatch.setattr(nr, "_add_face", original)
    lib.conn.execute("UPDATE spbf_native_retry SET retry_at=0")
    lib.people[901].name = "Named"
    assert lib.run()["failed"] == 1
    assert lib.adds == [5, 901]
    assert len(lib.people) == 1


def test_distinct_action_pool_and_changed_evidence(monkeypatch):
    from spbf import native_review as nr

    lib = _review_library(monkeypatch)
    lib.queue(1)
    lib.run()
    lib.queue(2)
    groups = nr.ReviewGroups(lib.conn, "personal", 10)
    face = nr.ReviewFace(2, 2, 2, 2)
    assert groups.choose("other", 42, face) is None
    assert groups.choose("assignment", 42, face) == 901
    lib.conn.execute("DELETE FROM embeddings WHERE face_id=1")
    assert lib.run()["failed"] == 0
    assert lib.adds == [5, 5]


@pytest.fixture
def disagreements(monkeypatch):
    import json
    from spbf import native_review as nr

    lib = _review_library(monkeypatch)
    for fid in (1, 2):
        lib.queue(fid, kind="reassign")
        payload = dict(face_id=fid, photo_id=fid, space="personal", syno_face_id=fid,
                       from_person_id=7, from_person_name="Alice", person_id=42,
                       from_similarity=.3, bbox_normalized=[.1, .2, .3, .4])
        lib.conn.execute("UPDATE review_queue SET payload_json=?, confidence=.99 WHERE item_id=?",
                         (json.dumps(payload), fid))
        lib.photos[fid] = SimpleNamespace(face_id=fid, person_id=7, name="Alice",
                                         bbox=SimpleNamespace(as_tuple=lambda: (.1,.2,.3,.4)))
    lib.conn.execute("ALTER TABLE faces ADD COLUMN det_score REAL DEFAULT .95")
    lib.move = lambda **kwargs: nr.process(
        lib.conn, lib.client, "personal",
        Policy(native_review=True, auto_assign=True, calibrated=True, **kwargs))
    return lib


def test_disagreement_opt_in_preview_budget_and_human_edit(disagreements):
    from spbf import native_review as nr

    lib = disagreements
    first, second = nr.preview(lib.conn, "personal", Policy())["faces"]
    assert first["source"] == {"face_id": 1, "person_id": 7}
    assert first["target"] == {"new_group": True}
    assert "SPBF_REASSIGN_REVIEW_ENABLED" in first["blocked_by"]
    assert second["target"] == {"new_group": True, "seed_review_id": 1}
    assert lib.move(write=True)["face_writes"] == 0
    assert lib.move(reassign_review=True)["face_writes"] == 0
    assert lib.move(write=True, reassign_review=True, max_writes=1)["face_writes"] == 1
    assert lib.photos[1].person_id == 901
    assert lib.photos[2].person_id == 7
    assert lib.move(write=True, reassign_review=True)["face_writes"] == 1
    assert lib.photos[2].person_id == 901
    assert not lib.adds
    lib.photos[1].person_id, lib.photos[1].name = 7, "Alice"
    lib.conn.execute("UPDATE review_queue SET status='pending'")
    assert lib.move(write=True, reassign_review=True)["face_writes"] == 0
    assert lib.photos[1].person_id == 7


@pytest.mark.parametrize("change", ["name", "person_id", "face_id", "bbox", "score", "margin",
                                    "detector", "mapping", "missing"])
def test_disagreement_skips_unsafe_source(disagreements, change):
    lib = disagreements
    lib.conn.execute("DELETE FROM review_queue WHERE item_id=2")
    if change == "bbox":
        lib.photos[1].bbox.as_tuple = lambda: (.5,.5,.7,.7)
    elif change == "score":
        lib.conn.execute("UPDATE review_queue SET confidence=.55")
    elif change == "margin":
        lib.conn.execute("UPDATE review_queue SET payload_json=json_set(payload_json,'$.from_similarity',.95)")
    elif change == "detector":
        lib.conn.execute("UPDATE faces SET det_score=.49")
    elif change == "mapping":
        lib.conn.execute("UPDATE clusters SET mapped_person_id=99")
    elif change == "missing":
        del lib.photos[1]
    else:
        setattr(lib.photos[1], change, "Renamed" if change == "name" else 999)
    stats = lib.move(write=True, reassign_review=True)
    assert stats["face_writes"] == stats["failed"] == 0
    assert not lib.people and not lib.adds


def test_disagreement_interrupted_move_is_never_replayed(disagreements, monkeypatch):
    lib = disagreements
    call = lib.client.call

    def timeout(*args, **kwargs):
        call(*args, **kwargs)
        raise TimeoutError

    monkeypatch.setattr(lib.client, "call", timeout)
    assert lib.move(write=True, reassign_review=True, max_writes=1)["failed"] == 1
    lib.photos[1].person_id, lib.photos[1].name = 7, "Alice"
    lib.conn.execute("DELETE FROM spbf_native_retry")
    monkeypatch.setattr(lib.client, "call", call)
    assert lib.move(write=True, reassign_review=True)["face_writes"] == 1
    assert lib.photos[1].person_id == 7


def test_conflicting_predictions_do_not_compete_by_queue_order(disagreements):
    from spbf import native_review as nr

    lib = disagreements
    lib.conn.execute("""
        UPDATE review_queue SET payload_json=(
            SELECT json_set(payload_json, '$.person_id', 43) FROM review_queue WHERE item_id=1
        ) WHERE item_id=2
    """)
    assert not nr.preview(lib.conn, "personal", Policy())["faces"]
    assert lib.move(write=True, reassign_review=True)["face_writes"] == 0


def test_disagreement_does_not_extend_named_group(disagreements):
    lib = disagreements
    lib.move(write=True, reassign_review=True, max_writes=1)
    lib.people[901].name = "Human choice"
    lib.photos[1].name = "Human choice"
    assert lib.move(write=True, reassign_review=True)["failed"] == 0
    assert lib.photos[1].name == "Human choice"
    assert lib.photos[2].person_id == 902
    assert not lib.adds


@pytest.mark.parametrize("detector,nearest,expected", [
    ("scrfd", False, "auto_assign"),
    ("scrfd", True, "unnamed_group"),
    ("other", False, "unnamed_group"),
])
def test_route_specific_floor(detector, nearest, expected):
    import json
    payload = {"space": "personal", "detector": detector}
    if nearest:
        payload["nearest_person"] = {"margin": .2}
    row = {"kind": "low_confidence", "confidence": .95, "payload_json": json.dumps(payload)}
    policy = Policy(native_review=True, calibrated=True, auto_assign=True,
                    assignment_floors={"personal:cluster:scrfd": .95,
                                       "personal:nearest:scrfd": .98})
    assert _mode(row, policy) == expected
