import json
import sqlite3

import numpy as np
import pytest

from spbf import compare_clustering, hybrid


def test_density_peels_chain_and_retains_triangle(tmp_settings):
    tmp_settings.clustering.min_cluster_size = 2
    indices = np.array([[1, 2, -1], [0, 2, -1], [0, 1, 3], [2, 4, -1], [3, -1, -1]])
    info = {}
    groups = compare_clustering._density(
        indices, np.full(indices.shape, 0.8), tmp_settings, info
    )
    assert info["pruned_as_noise"] == 2
    assert [3] in groups and [4] in groups
    assert sorted(i for g in groups for i in g) == list(range(5))


def test_selective_subdivision():
    indices = np.array([[1, 2], [0, 2], [3, 1], [2, 1], [5, 6], [4, 6], [4, 5]])
    sims = np.array(
        [
            [0.9, 0.52],
            [0.9, 0.52],
            [0.9, 0.52],
            [0.9, 0.52],
            [0.6, 0.1],
            [0.6, 0.6],
            [0.1, 0.6],
        ]
    )
    groups = [[0, 1, 2, 3], [4, 5, 6]]
    for photos, labels, limit in [
        ([1, 2, 1, 3, 4, 5, 6], [None] * 7, 10),
        (range(7), ["a", None, "b", None, None, None, None], 10),
        (range(7), [None] * 7, 3),
    ]:
        parts = hybrid._split(
            groups,
            indices,
            sims,
            photos,
            labels,
            lambda i, j: sims[i, 0],
            limit,
            0.5,
            0.5,
        )
        assert parts == [[0, 1], [2, 3], [4, 5, 6]]


def test_appearance_support_without_chaining():
    groups = [[0, 1, 2], [3], [4, 5], [6]]
    indices = np.array(
        [
            [1, 2, 3, 4],
            [0, 2, 3, 4],
            [0, 1, 3, 4],
            [1, 2, 4, 5],
            [5, 3, 1, 2],
            [4, 3, 1, 2],
            [1, 3, 4, 5],
        ]
    )

    def run(rival=0.1, photos=range(7), labels=None):
        def score(i, j):
            return {
                (1, 2): 0.7,
                (1, 3): 0.38,
                (2, 3): 0.39,
                (3, 4): rival,
                (3, 5): rival,
                (4, 5): 0.9,
                (1, 6): 0.4,
                (3, 6): 0.5,
            }.get((i, j), 0.1)

        return hybrid._attach(
            groups,
            indices,
            photos,
            labels or [None] * 7,
            score,
            10,
            0.5,
            0.36,
            0.3,
            0.06,
        )

    after, added = run()
    assert after == [[0, 1, 2, 3], [4, 5], [6]]
    assert added[3][0] == pytest.approx(0.385)
    assert not run(rival=0.35)[1]
    assert not run(photos=[1, 2, 3, 1, 4, 5, 6])[1]
    assert not run(labels=["known"] + [None] * 6)[1]
    assert groups[0] == [0, 1, 2]


def test_hybrid_readonly(tmp_settings, db_helpers):
    h = db_helpers
    for n, v in enumerate(([1.0, 0.0], [1.0, 0.0], [0.38, 0.925], [-1.0, 0.0]), 1):
        h.insert_photo("personal", n)
        fid = h.insert_face("personal", n, 100, 100, 150, 200)
        for model in ["arcface", "other"]:
            h.insert_embedding(fid, model, v)
    h.conn.execute("UPDATE faces SET det_score=.99")
    h.commit()
    with sqlite3.connect(
        tmp_settings.storage.db_path.as_uri() + "?mode=ro", uri=True
    ) as conn:
        conn.row_factory = sqlite3.Row
        result = hybrid.compare(conn, tmp_settings, "personal")
        assert hybrid.compare(conn, tmp_settings, "shared")["faces"] == 0
        assert conn.total_changes == 0
    json.dumps(result, allow_nan=False)
    assert "equal_weights" in result["embeddings"]
    assert result["embeddings"]["models"]["arcface"]["nearest"]["count"] == 4
    assert [t["edge"] for t in result["trials"]] == [0.4, 0.5]
    for trial in result["trials"]:
        assert trial["unnamed_preview"]["attachments"] == 1
        assert trial["isolated_unnamed"]["short_side_px"]["p50"] == 150
        for changes in trial["versus_baselines"].values():
            assert changes["clean_groups_kept_together"] == 1
            assert changes["new_singletons"] == 0
            assert changes["unlabelled_singletons_grouped"] == 1
    path = tmp_settings.storage.data_dir / "spbf-hybrid-personal.html"
    assert "Previously isolated" in path.read_text()
    assert not path.stat().st_mode & 0o077


def test_retrieval_excludes_self_and_unrepeatable_identities():
    a = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    result = hybrid.diagnostics._retrieval({"a": a, "b": b}, a, ["p", "p", "q", None])
    assert result["probes"] == result["configured_hits"] == 2
    assert result["model_hits"] == {"a": 2, "b": 0}
    assert result["equal_weight_hits"] == 2
