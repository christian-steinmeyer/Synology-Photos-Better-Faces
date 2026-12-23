import json

import pytest

from spbf import native_pipeline, native_review


@pytest.fixture
def library(db_helpers, tmp_settings):
    h = db_helpers

    def add(pid, count, space="personal"):
        h.insert_person(space, pid, f"Name {pid}")
        h.conn.execute(
            "UPDATE persons SET item_count=? WHERE space=? AND id=?",
            (count, space, pid),
        )
        for index in range(count):
            photo = pid * 100 + index
            h.insert_photo(space, photo)
            fid = h.insert_face(space, photo, 100, 100, 200, 200)
            h.insert_embedding(fid, "arcface", [1.0, 0.0])
            h.insert_syno_face(space, photo, photo, pid, (0.1, 0.1, 0.3, 0.3))
            h.insert_person_photo(space, pid, photo)
        h.conn.execute("UPDATE faces SET det_score=.99")
        h.commit()

    def plan(budget=20, live=False):
        policy = native_review.Policy(write=live, native_review=True, max_writes=budget)
        assert (
            native_pipeline.invoke(
                h.conn, tmp_settings, ["personal"], policy, object() if live else None
            )
            == 0
        )
        return json.loads(
            (tmp_settings.storage.data_dir / "spbf-preview-personal.json").read_text()
        )

    return add, plan


def test_preview_preserves_both_names(library, db_helpers):
    add, plan = library
    add(1, 7)
    add(2, 5)
    preview = plan(budget=4)
    (pair,) = preview["named_groups"]
    assert pair["outcome"] == "blocked_unverified_staging"
    assert pair["source"]["person_id"] == 2
    assert pair["source"]["faces"] == pair["source"]["photos"] == 5
    assert pair["target"]["person_id"] == 1
    assert not pair["fits_budget"]
    assert not preview["faces"]
    assert plan(live=True)["named_groups"][0]["fits_budget"]
    assert [
        r[0] for r in db_helpers.conn.execute("SELECT name FROM persons ORDER BY id")
    ] == ["Name 1", "Name 2"]


@pytest.mark.parametrize(
    "reason",
    [
        "near_tie",
        "incomplete_membership",
        "same_photo",
        "identity_cleanup",
        "conflicting_pairs",
    ],
)
def test_abstain(library, db_helpers, reason):
    add, plan = library
    add(1, {"conflicting_pairs": 5, "near_tie": 6}.get(reason, 7))
    add(2, 5)
    h = db_helpers
    if reason == "incomplete_membership":
        h.conn.execute("UPDATE persons SET item_count=10 WHERE id=1")
    elif reason == "same_photo":
        h.insert_person_photo("personal", 2, 100)
    elif reason == "identity_cleanup":
        h.conn.execute("""INSERT INTO review_queue(kind,payload_json,status,created_at)
            VALUES ('reassign','{"face_id":1,"space":"personal"}','hidden',1)""")
    elif reason == "conflicting_pairs":
        add(3, 5)
    h.commit()
    entries = plan()["named_groups"]
    assert entries and all(e["reason"] == reason and "source" not in e for e in entries)


def test_hidden_pair_stays_dismissed(library, db_helpers):
    add, plan = library
    add(1, 7)
    add(2, 5)
    assert plan(live=True)["named_groups"]
    db_helpers.conn.execute(
        "UPDATE review_queue SET status='hidden' WHERE kind='merge_named'"
    )
    db_helpers.commit()
    assert not plan()["named_groups"]


@pytest.mark.parametrize("reason", ["weak_duplicate_evidence", "mixed_membership"])
def test_group_size_is_not_duplicate_evidence(
    library, db_helpers, tmp_settings, reason
):
    import struct

    add, plan = library
    add(1, 7)
    add(2, 5)
    tmp_settings.crossref.majority = 0.9
    tmp_settings.crossref.nearest_person_sim = 1.0
    count = 5 if reason == "weak_duplicate_evidence" else 1
    db_helpers.conn.execute(
        "UPDATE embeddings SET vec=? WHERE face_id BETWEEN 8 AND ?",
        (struct.pack("<ff", 0.55, (1 - 0.55**2) ** 0.5), 7 + count),
    )
    db_helpers.commit()
    (pair,) = plan()["named_groups"]
    assert pair["reason"] == reason
    assert "source" not in pair


def test_cross_space_pair_is_not_a_candidate(library, db_helpers, tmp_settings):
    add, _ = library
    add(1, 7)
    add(2, 5, space="shared")
    spaces = ["personal", "shared"]
    native_pipeline.invoke(
        db_helpers.conn, tmp_settings, spaces, native_review.Policy()
    )
    for space in spaces:
        path = tmp_settings.storage.data_dir / f"spbf-preview-{space}.json"
        assert not json.loads(path.read_text())["named_groups"]


def _warnings(conn, settings):
    directory = settings.storage.data_dir
    native_review._report(conn, directory)
    return [
        item
        for item in json.loads((directory / "spbf-issues.json").read_text())
        if item["type"] == "identity_warning"
    ]


def test_revalidated_pair_refreshes_report_in_place(library, db_helpers, tmp_settings):
    add, plan = library
    add(1, 7)
    add(2, 5)
    plan(live=True)
    conn = db_helpers.conn
    (original,) = _warnings(conn, tmp_settings)
    conn.execute("UPDATE persons SET name='Corrected' WHERE id=2")
    db_helpers.commit()
    plan()
    assert _warnings(conn, tmp_settings) == [original]
    plan(live=True)
    (updated,) = _warnings(conn, tmp_settings)
    assert updated["id"] == original["id"]
    assert updated["details"]["person_b"]["name"] == "Corrected"


def test_withdrawn_pair_leaves_report(library, db_helpers, tmp_settings):
    add, plan = library
    add(1, 7)
    add(2, 5)
    plan(live=True)
    conn = db_helpers.conn
    assert _warnings(conn, tmp_settings)
    conn.execute("UPDATE faces SET det_score=.01 WHERE photo_id>=200")
    db_helpers.commit()
    assert not plan(live=True)["named_groups"]
    assert not _warnings(conn, tmp_settings)


def test_pair_refresh_respects_scope_and_decisions(library, db_helpers, tmp_settings):
    add, plan = library
    add(1, 7)
    add(2, 5)
    conn = db_helpers.conn
    for space, status in [("shared", "pending"), ("personal", "hidden")]:
        payload = {
            "person_a": {"space": space, "person_id": 2},
            "person_b": {"space": space, "person_id": 1},
        }
        conn.execute(
            """
            INSERT INTO review_queue(kind,payload_json,status,created_at)
            VALUES ('merge',?,?,1)
        """,
            (json.dumps(payload), status),
        )
    db_helpers.commit()
    assert not plan(live=True)["named_groups"]
    assert [
        r[0] for r in conn.execute("SELECT status FROM review_queue ORDER BY item_id")
    ] == ["pending", "hidden"]
    (warning,) = _warnings(conn, tmp_settings)
    assert warning["details"]["person_a"]["space"] == "shared"


def test_revalidation_distinguishes_pairs_and_accepts_reversed_order(
    library, db_helpers, tmp_settings
):
    add, plan = library
    for pid in (1, 2, 3):
        add(pid, 5)
    conn = db_helpers.conn
    plan(live=True)
    original = _warnings(conn, tmp_settings)
    assert len(original) == 3
    for warning in original:
        payload = warning["details"]
        reversed_pair = {"person_a": payload["person_b"], "person_b": payload["person_a"]}
        conn.execute(
            "UPDATE review_queue SET payload_json=? WHERE item_id=?",
            (json.dumps(reversed_pair), warning["id"]),
        )
    db_helpers.commit()
    plan(live=True)
    assert _warnings(conn, tmp_settings) == original
