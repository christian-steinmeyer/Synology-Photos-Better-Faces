"""Integration coverage for one headless invocation against a migrated account DB."""

import json
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from spbf import native_pipeline as pipeline
from spbf import native_review as review

SPACE = "personal"
BOX = (0.1, 0.1, 0.3, 0.3)


@pytest.fixture
def account(db_helpers, tmp_settings, monkeypatch):
    h = db_helpers
    photos = {}
    events = []
    for pid, name in [(10, "Alice"), (20, "Bob")]:
        h.insert_person(SPACE, pid, name)
    # Face 5 is on Bob but looks like Alice. Face 7 is genuinely new.
    for fid in range(1, 8):
        h.insert_photo(SPACE, fid)
        h.insert_face(SPACE, fid, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [0.0, 1.0] if fid == 6 else [1.0, 0.0])
        if fid == 7:
            continue
        pid = 10 if fid <= 4 else 20
        h.insert_syno_face(SPACE, fid + 100, fid, pid, BOX)
        h.insert_person_photo(SPACE, pid, fid)
        photos[fid] = SimpleNamespace(
            face_id=fid + 100,
            person_id=pid,
            name="Alice" if pid == 10 else "Bob",
            bbox=SimpleNamespace(as_tuple=lambda: BOX),
        )
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()

    def faces(client, space, photo):
        events.append(("read", photo))
        return [photos[photo]] if photo in photos else []

    def person(client, space, pid):
        return SimpleNamespace(
            id=pid,
            space=space,
            name={10: "Alice", 20: "Bob"}.get(pid, ""),
            item_count=20,
        )

    monkeypatch.setattr(pipeline.foto, "list_item_faces", faces)
    monkeypatch.setattr(pipeline.foto, "get_person", person)

    class Client:
        def api_name(self, space, suffix):
            return space

        def version_for(self, api, version):
            return version

        def call(self, api, method, **kwargs):
            if method == "separate":
                photo = kwargs["face_id"][0] - 100
                assert photos[photo].person_id == 20
                events.append(("move", photo))
                photos[photo].person_id, photos[photo].name = 99, ""
            else:
                assert method == "add_face"
                photo = kwargs["id_item"]
                assert photo not in photos
                events.append(("add", photo))
                photos[photo] = SimpleNamespace(
                    face_id=photo + 100,
                    person_id=kwargs["face"][0]["person_id"],
                    name="Alice",
                    bbox=SimpleNamespace(as_tuple=lambda: BOX),
                )
            return {}

    def run(live=True, **kwargs):
        options = {
            "write": live,
            "native_review": True,
            "reassign_review": True,
            "auto_assign": True,
            "calibrated": True,
            "assignment_floors": {"personal:cluster:scrfd": .9},
        }
        options.update(kwargs)
        return pipeline.invoke(
            h.conn,
            tmp_settings,
            [SPACE],
            review.Policy(**options),
            Client() if live else None,
        )

    def plan():
        return json.loads(
            (tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text()
        )

    def queue(fid, target, status="pending", confidence=0.11):
        payload = {"face_id": fid, "person_id": target, "space": SPACE, "photo_id": fid}
        h.conn.execute(
            """
            INSERT INTO review_queue(kind,payload_json,status,created_at,confidence)
            VALUES ('assign',?,?,1,?)
        """,
            (json.dumps(payload), status, confidence),
        )
        h.commit()

    return SimpleNamespace(
        conn=h.conn, run=run, plan=plan, events=events, photos=photos, queue=queue
    )


def test_cleanup_refresh_then_fresh_assignment(account):
    a = account
    a.queue(5, 10, confidence=1.0)
    a.queue(7, 20, confidence=1.0)
    a.queue(7, 10)
    assert a.run() == 0
    assert [e for e in a.events if e[0] != "read"] == [("move", 5), ("add", 7)]
    assert a.events.count(("read", 5)) == 3
    assert a.photos[7].person_id == 10
    assert a.conn.execute("SELECT person_id FROM syno_faces WHERE photo_id=5").fetchone()[0] == 99
    assert (
        a.conn.execute("SELECT person_id FROM person_photos WHERE photo_id=5").fetchone()[0] == 99
    )
    rows = a.conn.execute("SELECT status,confidence FROM review_queue ORDER BY item_id").fetchall()
    assert [r["status"] for r in rows] == [
        "superseded",
        "superseded",
        "applied",
        "applied",
    ]
    assert rows[2]["confidence"] == pytest.approx(1)
    a.events.clear()
    assert a.run() == 0
    assert not a.events


def test_preview_is_rollback_only_and_shares_budget(account):
    a = account
    a.queue(7, 20)
    assert a.run(live=False, max_writes=1) == 0
    assert [(e["local_face_id"], e["outcome"]) for e in a.plan()["faces"]] == [
        (5, "write"),
        (7, "write_budget"),
    ]
    assert not a.events
    assert a.conn.execute("SELECT COUNT(*) FROM cluster_runs").fetchone()[0] == 0
    assert a.conn.execute("SELECT status FROM review_queue").fetchone()[0] == "pending"
    assert a.run(max_writes=1) == 0
    assert 7 not in a.photos


def test_hidden_claim_stays_hidden(account):
    account.queue(7, 10, "hidden")
    assert account.run() == 0
    assert 7 not in account.photos
    assert (
        account.conn.execute("SELECT status FROM review_queue WHERE item_id=1").fetchone()[0]
        == "hidden"
    )


@pytest.mark.parametrize("reason", ["disabled", "renamed", "failed", "deferred"])
def test_disputed_face_never_votes_or_becomes_new(account, monkeypatch, reason):
    a = account
    if reason == "renamed":
        a.photos[5].name = "Edited"
    if reason == "failed":
        monkeypatch.setattr(review, "_separate_unnamed", lambda *args, **kw: 1 / 0)
    if reason == "deferred":
        a.conn.execute("UPDATE faces SET det_score=.85 WHERE face_id=5")
        a.conn.commit()
    assert a.run(reassign_review=reason != "disabled") == int(reason == "failed")
    assert a.photos[5].person_id == 20
    assert a.photos[7].person_id == 10
    assert not a.conn.execute("""
        SELECT 1 FROM cluster_members WHERE face_id=5 AND run_id=(SELECT MAX(run_id) FROM cluster_runs)
    """).fetchone()


def test_weak_and_photo_only_labels_are_not_references(account):
    a = account
    a.conn.execute("DELETE FROM syno_faces WHERE photo_id=1")
    a.conn.execute("UPDATE faces SET det_score=.01 WHERE face_id IN (2,3,4)")
    a.conn.commit()
    a.run(live=False)
    assert not any(e["mode"] == "auto_assign" for e in a.plan()["faces"])


def test_current_target_and_detection_threshold_override_saved_confidence(account, tmp_settings):
    account.queue(7, 10, confidence=1.0)
    tmp_settings.detection.scrfd_score = 0.98
    account.conn.execute("UPDATE faces SET det_score=.97 WHERE face_id=7")
    account.conn.commit()
    assert account.run() == 0
    assert 7 not in account.photos
    assert (
        account.conn.execute("SELECT status FROM review_queue WHERE item_id=1").fetchone()[0]
        == "superseded"
    )


def test_live_target_rename_blocks_direct_assignment(account, monkeypatch):
    original = pipeline.foto.get_person

    def renamed(client, space, pid):
        person = original(client, space, pid)
        if pid == 10:
            person.name = "Renamed"
        return person

    monkeypatch.setattr(pipeline.foto, "get_person", renamed)
    assert account.run() == 0
    assert 7 not in account.photos


def test_dry_cycle_persists_local_results_without_changing_tags(account, tmp_settings):
    a = account
    a.queue(7, 20)
    policy = review.Policy(
        native_review=True, reassign_review=True, auto_assign=True, calibrated=True
    )
    assert pipeline.invoke(a.conn, tmp_settings, [SPACE], policy, persist=True) == 0
    assert not a.events
    assert (
        a.conn.execute("SELECT person_id FROM person_photos WHERE photo_id=5").fetchone()[0] == 20
    )
    assert (
        a.conn.execute("SELECT status FROM review_queue WHERE item_id=1").fetchone()[0]
        == "superseded"
    )
    assert (
        a.conn.execute("SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0]
        == 2
    )
    assert a.run() == 0
    assert a.photos[7].person_id == 10


def test_interrupted_refresh_quarantines_photo(account, db_helpers, monkeypatch):
    h = db_helpers
    fid = h.insert_face(SPACE, 5, 600, 600, 200, 200)
    h.insert_embedding(fid, "arcface", [1.0, 0.0])
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()

    def failed(*args):
        raise TimeoutError

    monkeypatch.setattr(pipeline, "_refresh", failed)
    assert account.run() == 1
    assert account.photos[7].person_id == 10
    assert not h.conn.execute(
        """
        SELECT 1 FROM cluster_members WHERE face_id=? AND run_id=(SELECT MAX(run_id) FROM cluster_runs)
    """,
        (fid,),
    ).fetchone()


def test_outlier_only_path_with_no_replacement(account, tmp_settings):
    # The second source has one dissimilar sibling and no credible replacement.
    tmp_settings.crossref.min_labeled = 8
    tmp_settings.crossref.nearest_person_sim = 1.0
    rule = replace(review.Policy().outliers, retain=1)
    assert (
        account.run(native_review=False, auto_assign=False, outlier_review=True, outliers=rule) == 0
    )
    assert account.photos[5].person_id == 99
    assert account.plan()["faces"][0]["mode"] == "outlier_review"
    assert 7 not in account.photos


def test_stale_synced_boxes_cannot_supply_votes(account):
    account.conn.execute("UPDATE photos SET synced_at=synced_at+1000 WHERE id<7")
    account.conn.commit()
    assert account.run(live=False) == 0
    assert not account.plan()["faces"]
    assert [(e["local_face_id"], e["reason"]) for e in account.plan()["skipped_detections"]
            if e["local_face_id"] == 7] == [(7, "below_review_minimum")]
    assert account.run(native_review=True) == 0
    assert not account.events


def test_hidden_dispute_cannot_return_as_outlier(account, tmp_settings):
    tmp_settings.crossref.min_labeled = 8
    tmp_settings.crossref.nearest_person_sim = 1.0
    account.queue(5, 10, "hidden")
    account.conn.execute("UPDATE review_queue SET kind='reassign'")
    account.conn.commit()
    assert (
        account.run(native_review=False, outlier_review=True, outliers=replace(review.Policy().outliers, retain=1)) == 0
    )
    assert not account.events


def test_staged_outlier_remains_in_calibration_partition_only(account, tmp_settings):
    from spbf import native_outliers

    tmp_settings.crossref.min_labeled = 8
    tmp_settings.crossref.nearest_person_sim = 1.0
    rule = replace(review.Policy().outliers, retain=1)
    policy = review.Policy(outlier_review=True, outliers=rule)
    pipeline.invoke(account.conn, tmp_settings, [SPACE], policy, persist=True)
    latest = account.conn.execute("SELECT MAX(run_id) FROM cluster_runs").fetchone()[0]
    assert not account.conn.execute(
        "SELECT 1 FROM cluster_members WHERE run_id=? AND face_id=5", (latest,)
    ).fetchone()
    metrics = native_outliers.discover(account.conn, tmp_settings, SPACE, rule, calibrate=True)
    assert metrics["random"]["correct"] == 6
    assert metrics["random"]["correct_moved"] == 1


@pytest.fixture
def partial_group(db_helpers, tmp_settings, monkeypatch):
    h = db_helpers
    tmp_settings.crossref.new_person_min_faces = 3
    tmp_settings.crossref.new_person_min_photos = 3
    for photo in range(1, 4):
        h.insert_photo(SPACE, photo)
        fid = h.insert_face(SPACE, photo, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [1.0, 0.0])
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()
    photos, calls = {}, []
    group = SimpleNamespace(id=90, space=SPACE, name="")
    monkeypatch.setattr(review, "_staging_person", lambda *args: 77)
    monkeypatch.setattr(
        review.foto, "list_item_faces", lambda c, s, p: [photos[p]] if p in photos else []
    )
    monkeypatch.setattr(review.foto, "get_person", lambda c, s, p: group)

    class Client:
        interrupt = False

        def api_name(self, space, suffix):
            return space

        def version_for(self, api, version):
            return version

        def call(self, api, method, **kwargs):
            if method == "add_face":
                photo = kwargs["id_item"]
                pid = kwargs["face"][0]["person_id"]
                calls.append(("add", photo, pid))
                assert photo not in photos
                photos[photo] = SimpleNamespace(
                    face_id=photo + 100,
                    person_id=pid,
                    name="Staging" if pid == 77 else "",
                    bbox=SimpleNamespace(as_tuple=lambda: BOX),
                )
            else:
                assert method == "separate"
                photo = kwargs["face_id"][0] - 100
                calls.append(("separate", photo))
                if self.interrupt:
                    raise TimeoutError
                photos[photo].person_id, photos[photo].name = 90, ""
            return {}

    client = Client()

    def run(live=True, enabled=True, budget=1):
        policy = review.Policy(native_review=enabled, write=live, max_writes=budget)
        return pipeline.invoke(h.conn, tmp_settings, [SPACE], policy, client if live else None)

    def plan():
        return json.loads(
            (tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text()
        )["faces"]

    return SimpleNamespace(
        conn=h.conn, photos=photos, calls=calls, client=client, group=group, run=run, plan=plan
    )


def test_partial_cluster_reuses_original_group_through_singleton(partial_group):
    a = partial_group
    assert a.run() == 0
    rid = a.plan()[0]["review_id"]
    assert a.run(live=False) == 0
    assert a.plan()[0]["target"] == {"group_id": 90}
    assert a.run() == a.run() == a.run() == 0
    assert a.calls == [("add", 1, 77), ("separate", 1), ("add", 2, 90), ("add", 3, 90)]
    assert [tuple(r) for r in a.conn.execute("SELECT item_id,status FROM review_queue")] == [
        (rid, "applied")
    ]


@pytest.mark.parametrize("state", ["intent", "added", "separating"])
def test_failed_separation_recovered_without_another_add(partial_group, state):
    a = partial_group
    a.client.interrupt = True
    assert a.run() == 1
    assert a.run() == 0
    assert a.plan()[0]["outcome"] == "retry_backoff"
    a.conn.execute(
        "UPDATE spbf_native_journal SET state=?, syno_face_id=?",
        (state, None if state == "intent" else 101),
    )
    a.conn.execute("DELETE FROM spbf_native_retry")
    a.conn.commit()
    a.client.interrupt = False
    assert a.run(enabled=False) == a.run(live=False) == 0
    assert a.plan()[0]["recovery"]
    assert a.calls == [("add", 1, 77), ("separate", 1)]
    assert a.run() == 0
    assert a.calls[-1] == ("separate", 1)
    assert a.photos[1].person_id == 90
    assert a.conn.execute("SELECT state FROM spbf_native_journal").fetchone()[0] == "complete"
    assert not a.conn.execute(
        "SELECT * FROM cluster_members WHERE face_id=1 AND run_id=(SELECT MAX(run_id) FROM cluster_runs)"
    ).fetchone()
    assert a.run() == 0
    assert a.calls[-1] == ("add", 2, 90)


@pytest.mark.parametrize("edit", ["missing", "replaced", "moved"])
def test_interrupted_add_respects_later_edits(partial_group, edit):
    a = partial_group
    a.client.interrupt = True
    assert a.run() == 1
    a.conn.execute("DELETE FROM spbf_native_retry")
    a.conn.commit()
    if edit == "missing":
        del a.photos[1]
    elif edit == "replaced":
        a.photos[1].face_id = 999
    else:
        a.photos[1].person_id = 88
    assert a.run() == 1
    assert len(a.calls) == 2


def test_partial_cluster_does_not_replace_named_destination(partial_group):
    a = partial_group
    assert a.run() == 0
    a.group.name = "Human edit"
    assert a.run() == 0
    assert len(a.calls) == 2


def test_changed_embedding_blocks_partial_group_reuse(partial_group):
    a = partial_group
    assert a.run() == 0
    a.conn.execute("UPDATE embeddings SET vec=? WHERE face_id=1", (struct.pack("ff", 0.0, 1.0),))
    a.conn.commit()
    assert a.run() == 0
    assert len(a.calls) == 2


def test_recovery_after_lost_separation_response_is_read_only(partial_group):
    a = partial_group
    a.client.interrupt = True
    assert a.run() == 1
    a.photos[1].person_id, a.photos[1].name = 90, ""
    a.conn.execute("DELETE FROM spbf_native_retry")
    a.conn.commit()
    assert a.run() == 0
    assert len(a.calls) == 2
    assert a.run() == 0
    assert a.calls[-1] == ("add", 2, 90)


def test_staging_lookup_failure_revalidates_and_retries(account, monkeypatch):
    a = account
    options = {"auto_assign": False, "reassign_review": False}

    def unavailable(*args):
        raise TimeoutError("staging lookup")

    monkeypatch.setattr(review, "_staging_person", unavailable)
    assert a.run(**options) == 1
    rid = a.conn.execute("SELECT review_id FROM spbf_review_members WHERE face_id=7").fetchone()[0]
    assert not a.conn.execute("SELECT 1 FROM spbf_native_journal").fetchone()
    monkeypatch.setattr(review, "_staging_person", lambda *args: 20)
    assert a.run(live=False, **options) == 0
    assert any(e["review_id"] == rid and e["outcome"] == "retry_backoff" for e in a.plan()["faces"])
    assert a.conn.execute("SELECT 1 FROM spbf_review_members WHERE face_id=7").fetchone()
    assert a.run(**options) == 0
    assert 7 not in a.photos
    assert (
        a.conn.execute("SELECT status FROM review_queue WHERE item_id=?", (rid,)).fetchone()[0]
        == "pending"
    )
    a.conn.execute("UPDATE spbf_native_retry SET retry_at=0")
    a.conn.commit()
    assert a.run(**options) == 0
    assert a.run(**options) == 0
    assert [e for e in a.events if e[0] != "read"] == [("add", 7), ("move", 7)]
    assert (
        a.conn.execute("SELECT status FROM review_queue WHERE item_id=?", (rid,)).fetchone()[0]
        == "applied"
    )
    assert not a.conn.execute("SELECT 1 FROM spbf_native_retry").fetchone()


def test_unwritten_assignment_drops_stale_destination_but_preserves_intent(account):
    conn = account.conn
    review._journal(conn)
    for rid, fid, space in [(1, 1, SPACE), (2, 2, SPACE), (3, 3, "shared")]:
        groups = review.ReviewGroups(conn, space, 10)
        groups.record("assignment", 10, review.ReviewFace(rid, fid, fid, None), 90)
    review._note(conn, 2, 2, SPACE, 2, None, 90, "intent")
    pipeline._release_unwritten_assignments(conn, [SPACE])
    for table in ("spbf_native_groups", "spbf_review_members"):
        assert {r[0] for r in conn.execute(f"SELECT review_id FROM {table}")} == {2, 3}


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_preview_projects_successful_recovery_within_budget(partial_group, budget):
    a = partial_group
    a.client.interrupt = True
    assert a.run() == 1
    assert a.run(live=False, budget=budget) == 0
    assert [entry["outcome"] for entry in a.plan()] == ["retry_backoff"]
    a.conn.execute("DELETE FROM spbf_native_retry")
    a.conn.commit()
    a.client.interrupt = False
    assert a.run(live=False, budget=budget) == 0
    expected = [(i, "write" if i <= budget else "write_budget") for i in range(1, 4)]
    assert [(e["local_face_id"], e["outcome"]) for e in a.plan()] == expected
    assert len(a.calls) == 2
    assert a.conn.execute("SELECT state FROM spbf_native_journal").fetchone()[0] == "separating"
    assert not a.conn.execute("SELECT * FROM spbf_native_groups").fetchone()
    assert a.run(budget=budget) == 0
    assert [(e["local_face_id"], e["outcome"]) for e in a.plan()] == expected
    assert len(a.calls) == 2 + budget


def test_unvalidated_prediction_goes_to_review(account):
    account.run(live=False, assignment_floors={"personal:nearest:scrfd": .8})
    face = next(f for f in account.plan()["faces"] if f["local_face_id"] == 7)
    assert face["mode"] == "unnamed_group"
    assert face["reason"] == "unvalidated_route"
    assert face["route"] == "cluster"
    assert face["detector"] == "scrfd"


def test_weak_detection_explained(account):
    account.conn.execute("UPDATE faces SET det_score=.01 WHERE face_id=7")
    account.conn.commit()
    account.run(live=False)
    assert account.plan()["skipped_detections"][0]["reason"] == "weak_detection"
    assert all(f["local_face_id"] != 7 for f in account.plan()["faces"])


def test_route_holdout(account, tmp_settings):
    review._journal(account.conn)
    metrics = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, review.Policy())
    cluster, nearest = [row for row in metrics if row["floor"] == .9]
    assert cluster["masked"] == cluster["accepted"] == 1
    assert cluster["precision"] == cluster["coverage"] == 1
    assert nearest["coverage"] == 0
    assert nearest["precision"] is None
    assert not account.events
    assert not account.conn.execute("SELECT * FROM cluster_runs").fetchall()


def test_route_holdout_retains_other_space_votes(account, tmp_settings, db_helpers):
    h = db_helpers
    review._journal(account.conn)
    h.insert_person("shared", 10, "Other")
    for photo in range(1, 6):
        h.insert_photo("shared", photo)
        fid = h.insert_face("shared", photo, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [1.0, 0.0])
        h.insert_syno_face("shared", photo + 100, photo, 10, BOX)
        h.insert_person_photo("shared", 10, photo)
    h.conn.execute("UPDATE faces SET det_score=.99 WHERE space='shared'")
    h.commit()
    tmp_settings.crossref.nearest_person_sim = 1.0

    def cluster_metrics(spaces):
        tmp_settings.nas.spaces = spaces
        rows = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, review.Policy())
        assert all(row["masked"] == 1 for row in rows)
        return next(row for row in rows if row["route"] == "cluster" and row["floor"] == .9)

    assert cluster_metrics(["personal"])["accepted"] == 1
    assert cluster_metrics(["personal", "shared"])["accepted"] == 0


def test_route_holdout_quarantines_dismissed_disputes(account, tmp_settings):
    review._journal(account.conn)
    tmp_settings.crossref.min_labeled = 3
    tmp_settings.crossref.nearest_person_sim = 1.0
    account.conn.execute("UPDATE faces SET det_score=.01 WHERE face_id=5")

    def accepted():
        rows = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, review.Policy())
        return next(row["accepted"] for row in rows
                    if row["route"] == "cluster" and row["floor"] == .9)

    assert accepted() == 1
    account.queue(4, 20, "hidden")
    account.conn.execute("UPDATE review_queue SET kind='reassign' WHERE status='hidden'")
    account.conn.commit()
    assert accepted() == 0


@pytest.mark.parametrize("restriction", ["kind", "hidden"])
def test_route_holdout_excludes_disabled_proposals(account, tmp_settings, restriction):
    review._journal(account.conn)
    if restriction == "kind":
        tmp_settings.crossref.proposal_kinds = ["new_person"]
    else:
        tmp_settings.crossref.hidden_persons = "skip"
        account.conn.execute("UPDATE persons SET show=0 WHERE id=10")

    rows = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, review.Policy())
    assert rows
    for row in rows:
        assert row["masked"] == 1
        assert row["accepted"] == row["coverage"] == 0
        assert row["precision"] is None


def test_disabled_winner_does_not_block_eligible_runner_up(account, tmp_settings):
    tmp_settings.crossref.proposal_kinds = ["low_confidence"]
    payload = {"space": SPACE, "photo_id": 7, "face_id": 7}
    first = dict(kind="assign", person_key=(SPACE, 10), confidence=.99, payload=payload)
    second = dict(first, kind="low_confidence", confidence=.7, payload=dict(payload, face_id=8))
    winners, _ = pipeline.native_persistence.select_proposals(
        account.conn, tmp_settings, [first, second]
    )
    assert winners == [second]


def _assess_box(h, settings, photo, verdict):
    from synopticon.db.annotation_assessments import assessment_version

    settings.detection.validate_annotations = True
    h.conn.execute("""
        INSERT INTO annotation_assessments(
            space,syno_face_id,photo_id,x1,y1,x2,y2,cache_key,indexed_time,filesize,
            version,verdict,reason)
        SELECT s.space,s.syno_face_id,s.photo_id,s.x1,s.y1,s.x2,s.y2,p.cache_key,
               p.indexed_time,p.filesize,?,?,?
        FROM syno_faces s JOIN photos p ON p.space=s.space AND p.id=s.photo_id
        WHERE s.space=? AND s.photo_id=?
    """, (assessment_version(settings), verdict, "Visual crop evidence", SPACE, photo))
    h.commit()


@pytest.mark.parametrize("verdict,action", [
    ("high_confidence_non_face", "removal_candidate"),
    ("uncertain", "ignore"),
])
def test_nonface_preview_and_quarantine(account, tmp_settings, db_helpers, verdict, action):
    _assess_box(db_helpers, tmp_settings, 5, verdict)
    assert account.run(live=False) == 0
    plan = account.plan()
    item = next(r for r in plan["non_faces"]["annotations"] if r["photo_id"] == 5)
    assert item["action"] == action
    assert item["syno_face_id"] == 105
    assert item["local_face_ids"] == [5]
    assert item["evidence"] == "Visual crop evidence"
    assert all(f["local_face_id"] != 5 for f in plan["faces"])
    assert not account.events
    assert account.run(native_review=False) == 0
    assert not account.events
    assert not account.conn.execute("SELECT 1 FROM cluster_members WHERE face_id=5").fetchone()


def test_nonface_without_detection_and_changed_source(account, tmp_settings, db_helpers):
    h = db_helpers
    h.insert_photo(SPACE, 8)
    h.insert_syno_face(SPACE, 108, 8, 10, BOX)
    _assess_box(h, tmp_settings, 8, "high_confidence_non_face")

    def candidate():
        account.run(live=False)
        return next(r for r in account.plan()["non_faces"]["annotations"] if r["photo_id"] == 8)

    item = candidate()
    assert item["local_face_ids"] == []
    assert item["outcome"] == "blocked_unverified_removal"
    h.conn.execute("UPDATE photos SET cache_key='updated' WHERE id=8")
    h.commit()
    assert candidate()["action"] == "ignore"


def test_nonface_blocks_interrupted_staging(partial_group, tmp_settings, db_helpers):
    a = partial_group
    a.client.interrupt = True
    assert a.run() == 1
    db_helpers.insert_syno_face(SPACE, 101, 1, 77, BOX)
    _assess_box(db_helpers, tmp_settings, 1, "uncertain")
    a.conn.execute("DELETE FROM spbf_native_retry")
    a.conn.commit()
    a.client.interrupt = False
    assert a.run() == 0
    assert a.calls == [("add", 1, 77), ("separate", 1)]
    assert not any(e.get("recovery") for e in a.plan())


def test_validation_keeps_usable_votes_and_unrelated_detections(account, tmp_settings, db_helpers):
    h = db_helpers
    for photo in range(1, 5):
        _assess_box(h, tmp_settings, photo, "usable")
    h.conn.execute("UPDATE annotation_assessments SET face_id=photo_id")
    h.insert_syno_face(SPACE, 107, 7, 20, (.6, .6, .8, .8))
    _assess_box(h, tmp_settings, 7, "high_confidence_non_face")
    assert account.run(live=False) == 0
    assert [(f["local_face_id"], f["mode"]) for f in account.plan()["faces"]] == [
        (7, "auto_assign")
    ]
    assert not account.events


def test_outlier_calibration_rechecks_saved_cluster_evidence(account, tmp_settings, db_helpers):
    from spbf.native_outliers import Thresholds, discover

    h = db_helpers
    for photo in range(1, 7):
        _assess_box(h, tmp_settings, photo, "usable")
    h.conn.execute("UPDATE annotation_assessments SET face_id=photo_id")
    h.commit()
    assert account.run(native_review=False, auto_assign=False, reassign_review=False) == 0

    def pool_sizes():
        metrics = discover(h.conn, tmp_settings, SPACE, Thresholds(), calibrate=True)
        return {m["correct"] + m["corrupted"] for m in metrics.values()}

    assert pool_sizes() == {6}
    h.conn.execute("UPDATE annotation_assessments SET verdict='uncertain' WHERE face_id=1")
    assert pool_sizes() == {1}
    assert not account.events


def test_custom_routing_sweep(account, tmp_settings):
    review._journal(account.conn)
    policy = review.Policy()
    default = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, policy)
    detector = default[0]["detector"]
    policy = replace(policy, assignment_floors={f"{SPACE}:cluster:{detector}": .63})
    rows = pipeline.calibrate_routing(account.conn, tmp_settings, SPACE, policy, [.55, .4, .55])
    assert [r["floor"] for r in rows if r["route"] == "cluster"] == [.4, .55, .63]
    assert [r["floor"] for r in rows if r["route"] == "nearest"] == [.4, .55]
    assert not account.events


def test_routing_seed_reaches_holdout(account, tmp_settings, monkeypatch):
    from synopticon.eval import holdout

    review._journal(account.conn)
    original = holdout._stratified_mask
    seeds = []

    def capture(labels, fraction, seed):
        seeds.append(seed)
        return original(labels, fraction, seed)

    monkeypatch.setattr(holdout, "_stratified_mask", capture)
    args = account.conn, tmp_settings, SPACE, review.Policy()
    default = pipeline.calibrate_routing(*args)
    pipeline.calibrate_routing(*args, seed=7)
    assert pipeline.calibrate_routing(*args, seed=42) == default
    assert seeds == [42, 7, 42]
    assert not account.events


@pytest.mark.parametrize("faces,photos", [(8, 8), (3, 8), (8, 3)])
def test_unknown_stays_local_until_eighth_photo(partial_group, tmp_settings, db_helpers, faces, photos):
    tmp_settings.crossref.new_person_min_faces = faces
    tmp_settings.crossref.new_person_min_photos = photos
    a = partial_group

    def add(photo):
        db_helpers.insert_photo(SPACE, photo)
        fid = db_helpers.insert_face(SPACE, photo, 100, 100, 200, 200)
        db_helpers.insert_embedding(fid, "arcface", [1.0, 0.0])
        a.conn.execute("UPDATE faces SET det_score=.99 WHERE face_id=?", (fid,))
        a.conn.commit()

    for photo in range(4, 8):
        add(photo)
    assert a.run(live=False) == a.run() == 0
    assert not a.plan() and not a.calls
    assert a.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 7
    assert a.conn.execute("SELECT COUNT(DISTINCT face_id) FROM cluster_members").fetchone()[0] == 7
    assert not a.conn.execute("SELECT * FROM review_queue WHERE status='pending'").fetchall()
    report = json.loads((tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text())
    assert report["unknown_review"] == {"min_photos": 8, "deferred_faces": 7}

    add(8)
    assert a.run(live=False) == 0
    assert len(a.plan()) == 8
    assert len({r["review_id"] for r in a.plan()}) == 1
    assert not a.calls
    assert a.run() == a.run(budget=7) == 0
    assert a.calls == [("add", 1, 77), ("separate", 1)] + [
        ("add", i, 90) for i in range(2, 9)
    ]


def test_raising_minimum_supersedes_unwritten_group(partial_group, tmp_settings):
    a = partial_group
    assert a.run(enabled=False) == 0
    assert len(a.plan()) == 3
    tmp_settings.crossref.new_person_min_photos = 8
    assert a.run() == 0
    assert not a.plan() and not a.calls
    assert a.conn.execute("SELECT status FROM review_queue").fetchone()[0] == "superseded"


@pytest.mark.parametrize("reason", ["same_photo", "weak_pair", "oversized"])
def test_conflicting_group_never_seeds(partial_group, tmp_settings, reason):
    a = partial_group
    if reason == "same_photo":
        a.conn.execute("UPDATE faces SET photo_id=1, x=500 WHERE face_id=3")
    elif reason == "weak_pair":
        # A and C both match B but not one another.
        for fid, y in ((1, .6), (3, -.6)):
            a.conn.execute("UPDATE embeddings SET vec=? WHERE face_id=?",
                           (struct.pack("ff", .8, y), fid))
    a.conn.commit()
    for live in (False, True):
        policy = review.Policy(write=live, native_review=True, max_writes=1,
                               max_faces_per_group=2 if reason == "oversized" else 200)
        pipeline.invoke(a.conn, tmp_settings, [SPACE], policy, a.client if live else None)
        report = json.loads((tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text())
        assert not report["faces"]
        group, = report["blocked_review_groups"]
        if live:
            assert "recovered_review_groups" not in report
        else:
            strict, relaxed = report["recovered_review_groups"]
            assert [strict["floor"], relaxed["floor"]] == [0.6, 0.55]
            for trial in (strict, relaxed):
                suggestion, = trial["groups"]
                assert trial["face_count"] == len(set(suggestion["photo_ids"])) == 2
                assert suggestion["reason"] == reason
                assert suggestion["cluster_id"] == group["cluster_id"]
                assert suggestion["min_similarity"] >= trial["floor"]
        assert group["reason"] == reason
        assert sorted(group["local_face_ids"]) == [1, 2, 3]
        assert group["photo_count"] == (2 if reason == "same_photo" else 3)
        assert not a.calls


def test_separate_native_minimum(partial_group, tmp_settings, monkeypatch):
    monkeypatch.setenv("SPBF_REVIEW_MIN_PHOTOS", "4")
    policy = review.Policy.from_env()
    pipeline.invoke(partial_group.conn, tmp_settings, [SPACE], policy)
    assert not partial_group.plan()
    report = json.loads((tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text())
    assert report["unknown_review"] == {"min_photos": 4, "deferred_faces": 3}
    monkeypatch.setenv("SPBF_REVIEW_MIN_PHOTOS", "1")
    with pytest.raises(ValueError, match="SPBF_REVIEW_MIN_PHOTOS"):
        review.Policy.from_env()


def test_recovery_html_and_custom_floors(partial_group, tmp_settings, monkeypatch):
    a = partial_group
    monkeypatch.setenv("SPBF_PREVIEW_RECOVERY_FLOORS", "0.56,0.61,0.56")
    a.conn.execute("UPDATE embeddings SET vec=? WHERE face_id=3",
                   (struct.pack("ff", .58, (1 - .58**2)**.5),))
    a.conn.commit()
    folder = tmp_settings.storage.crops_dir / "01"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1_ctx.jpg").write_bytes(b"broken")
    Image.new("RGB", (20, 20)).save(folder / "1.jpg")
    path = tmp_settings.storage.data_dir / "spbf-preview-personal.json"
    pipeline.invoke(a.conn, tmp_settings, [SPACE], review.Policy())
    report = json.loads(path.read_text())
    assert not report["faces"]
    strict, relaxed = report["recovered_review_groups"]
    assert [strict["face_count"], relaxed["face_count"]] == [2, 3]
    assert relaxed["groups"][0]["min_similarity"] == pytest.approx(.58)
    html = path.with_suffix(".html").read_text()
    assert "weak pair" in html and "Minimum 0.5800" in html
    assert html.count("data:image/jpeg;base64,") == 2
    assert "Crop unavailable" in html
    assert not a.conn.execute("SELECT * FROM review_queue").fetchall()
    monkeypatch.setenv("SPBF_PREVIEW_RECOVERY_FLOORS", "nan")
    with pytest.raises(ValueError, match="SPBF_PREVIEW_RECOVERY_FLOORS"):
        pipeline.invoke(a.conn, tmp_settings, [SPACE], review.Policy())
    pipeline.invoke(a.conn, tmp_settings, [SPACE], review.Policy(), persist=True)
    assert "recovered_review_groups" not in json.loads(path.read_text())
    assert not a.calls


def test_unknowns_cannot_borrow_appearances_from_predictions_or_labels():
    fresh = SimpleNamespace(
        clusters={1: SimpleNamespace(members=list(range(8)))},
        face_ids=list(range(8)),
        predicted_person={1: (SPACE, 10)},
        new_persons=[{"kind": "new_person"}],
    )
    blocked, deferred = pipeline._route_unknowns(
        None, fresh, {0: (SPACE, 10)}, {}, review.Policy(review_min_photos=8)
    )
    assert not blocked and not fresh.new_persons
    assert deferred == dict.fromkeys(range(2, 8), "mixed_cluster")
    assert fresh.predicted_person == {1: (SPACE, 10)}
