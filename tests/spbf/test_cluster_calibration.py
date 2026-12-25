import json
import sqlite3

import numpy as np
import pytest

from spbf import cluster_calibration as calibration
from spbf import native_review as review


def test_purity_and_fragmentation():
    metrics = calibration._quality(
        [[0, 1, 2], [3], [4]], ["a", "a", "b", "a", None], [1, 2, 2, 3, 4]
    )
    assert metrics["mixed_named_clusters"] == metrics["same_photo_clusters"] == 1
    assert metrics["fragmented_identities"] == 1
    assert metrics["purity"] == 0.75
    assert metrics["named_pair_precision"] == metrics["named_pair_recall"] == 1 / 3


def test_subdivision_respects_weak_links_and_photos():
    indices = np.array([[1, 2], [0, 2], [1, 0]])
    sims = np.array([[0.9, 0.45], [0.9, 0.8], [0.8, 0.45]])

    def similarity(i, j):
        return [0.9, 0.45, 0.8][i + j - 1]

    def run(photos, floor):
        return calibration._review_stats(
            [[0, 1, 2]], indices, sims, photos, similarity, floor, review.Policy()
        )

    assert run([1, 2, 3], 0.4)["eligible_faces"] == 3
    assert run([1, 2, 3], 0.6)["potential_recovered_faces"] == 2
    assert run([1, 2, 1], 0.4)["largest_subgroup"] == 2
    assert run([1, 1, 1], 0.4)["potential_recovered_faces"] == 0


@pytest.mark.parametrize("initialized", [False, True])
def test_sqlite_read_only_sweep(tmp_settings, db_helpers, initialized):
    h = db_helpers
    if initialized:
        review._journal(h.conn)
    for pid in (1, 2):
        h.insert_person("personal", pid, "Secret" + str(pid))
    for n, vector in enumerate(
        ([1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [-1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]), 1
    ):
        h.insert_photo("personal", n)
        fid = h.insert_face("personal", n, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", vector)
        if n <= 3:
            h.insert_syno_face(
                "personal", 100 + n, n, 1 if n < 3 else 2, (0.1, 0.1, 0.3, 0.3)
            )
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()
    with sqlite3.connect(
        tmp_settings.storage.db_path.as_uri() + "?mode=ro", uri=True
    ) as conn:
        conn.row_factory = sqlite3.Row
        report = calibration.calibrate(
            conn, tmp_settings, "personal", [0.5, 0.9, 0.9], [0.7]
        )
        assert conn.total_changes == 0
        assert (
            calibration.calibrate(conn, tmp_settings, "shared", [0.5], [0.6])["faces"]
            == 0
        )
    assert "Secret" not in json.dumps(report, allow_nan=False)
    assert report["named_cosine"]["same_person"]["count"] == 1
    assert report["named_cosine"]["different_people"]["count"] == 2
    low, high = report["metrics"]
    assert low["mixed_named_clusters"] == 1
    assert high["mixed_named_clusters"] == 0
    assert high["isolated_nearest_cosine"]["count"] == 1
    assert [r["floor"] for r in high["review"]] == [0.6, 0.7]
    assert high["review"][0]["eligible_faces"] == 2
    assert tmp_settings.clustering.edge_threshold == 0.5


@pytest.mark.parametrize("journal_only", [True, False])
def test_partial_review_history_still_excludes_reserved_face(
    tmp_settings, db_helpers, journal_only
):
    h = db_helpers
    h.insert_photo("personal", 1)
    fid = h.insert_face("personal", 1, 100, 100, 200, 200)
    h.insert_embedding(fid, "arcface", [1.0, 0.0])
    h.conn.execute("UPDATE faces SET det_score=.99")
    review._journal(h.conn)
    if journal_only:
        h.conn.execute("DROP TABLE spbf_review_members")
        h.conn.execute(
            "INSERT INTO spbf_native_journal VALUES (1, ?, 'personal', 1, NULL, NULL, 'intent', 0)",
            (fid,),
        )
    else:
        h.conn.execute("DROP TABLE spbf_native_journal")
        h.conn.execute(
            "INSERT INTO spbf_review_members VALUES ('personal', ?, 1, 1, NULL, 'assignment', 1, 0)",
            (fid,),
        )
    h.commit()
    with sqlite3.connect(
        tmp_settings.storage.db_path.as_uri() + "?mode=ro", uri=True
    ) as conn:
        conn.row_factory = sqlite3.Row
        assert (
            calibration.calibrate(conn, tmp_settings, "personal", [], [])["faces"] == 0
        )
