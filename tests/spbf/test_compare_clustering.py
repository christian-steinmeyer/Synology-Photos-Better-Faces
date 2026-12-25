import json
import sqlite3

import numpy as np
import pytest

from spbf import compare_clustering as comparison


def test_reciprocal_and_noise():
    graph = np.array([[1], [0], [1]])
    assert comparison._mutual(graph).tolist() == [[1], [0], [-1]]
    assert graph[-1, 0] == 1
    assert comparison._partition(np.array([-1, 0, -1, 0])) == [[0], [1, 3], [2]]


def test_core_constraints():
    graph = np.array([[1, 2], [0, 2], [0, 1]])
    sims = np.ones_like(graph)

    def largest(photos, labels, limit=3):
        groups = comparison._cores(
            graph, sims, photos, labels, lambda i, j: 0.9, 0.5, limit
        )
        assert sorted(i for group in groups for i in group) == [0, 1, 2]
        return max(map(len, groups))

    assert largest([1, 2, 3], ["a", None, "a"]) == 3
    assert largest([1, 2, 3], ["a", None, "b"]) == 2
    assert largest([1, 2, 1], [None] * 3) == 2
    assert largest([1, 2, 3], [None] * 3, 2) == 2


def test_attachment_safeguards():
    cores = [[0, 1], [2, 3], [4], [5]]
    neighbours = [[], [], [], [], [0, 1, 2, 3], [0, 4]]

    def recover(rival=0.2, photos=range(6), anchors=None, weak=0.46):
        def score(i, j):
            if i in (2, 3):
                return rival
            return weak if i == 1 else 0.58

        return comparison._extend(
            cores, neighbours, photos, score, 4, 0.45, 0.4, 0.08, anchors
        )

    groups, added = recover()
    assert groups == [[0, 1, 4], [2, 3], [5]]
    assert added[4] == pytest.approx((0.52, 0.2, 2))
    assert not recover(rival=0.5)[1]
    assert not recover(photos=[1, 2, 3, 4, 1, 6])[1]
    assert not recover(weak=0.36)[1]
    assert not recover(anchors=["a", None, None, None, None, None])[1]
    assert cores[0] == [0, 1]


def test_balanced_recall():
    result = comparison._metrics(
        [[0, 1, 2], [3], [4]], ["a", "a", "a", "b", "b"], range(5)
    )
    assert result["macro_recall"] == 0.5
    assert result["named_pair_recall"] == 0.75
    assert result["size_histogram"] == {1: 2, 3: 1}


def test_read_only_comparison(tmp_settings, db_helpers):
    h = db_helpers
    for pid in (1, 2):
        h.insert_person("personal", pid, "Secret" + str(pid))
    for n, vector in enumerate(
        ([1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [-0.47, 0.883]),
        1,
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
        result = comparison.compare(conn, tmp_settings, "personal")
        assert comparison.compare(conn, tmp_settings, "shared")["faces"] == 0
        assert conn.total_changes == 0
    assert "Secret" not in json.dumps(result, allow_nan=False)
    assert result["blind"]["constrained"]["mixed_named_clusters"] == 1
    assert result["blind"]["two_stage"]["baseline_singletons_grouped"] == 1
    assert result["unnamed_preview"]["attachments"] == 1
    path = tmp_settings.storage.data_dir / "spbf-comparison-personal.html"
    html = path.read_text()
    assert "Baseline singleton" in html and "Added" in html
    assert "Face 1 ·" not in html and "Secret" not in html
    assert not path.stat().st_mode & 0o077
