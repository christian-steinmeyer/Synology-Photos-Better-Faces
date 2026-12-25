"""Offline, per-space calibration of the pre-cleanup neighbour graph."""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from functools import lru_cache

import numpy as np

from synopticon.cluster import crossref
from synopticon.config import load_settings

from . import native_pipeline as pipeline
from . import native_review as review
from . import nonfaces


def _distribution(values):
    result = {"count": len(values)}
    if len(values):
        for p, value in zip(
            (5, 25, 50, 75, 95), np.percentile(values, [5, 25, 50, 75, 95]), strict=True
        ):
            result[f"p{p}"] = round(float(value), 5)
    return result


def _similarities(vectors, truth):
    # Bound memory and work on large libraries. Sample faces before forming pairs.
    positions = [i for i, label in enumerate(truth) if label is not None]
    if len(positions) > 1024:
        positions = (
            np.random.default_rng(42).choice(positions, 1024, replace=False).tolist()
        )
    sample = vectors[positions]
    i, j = np.triu_indices(len(sample), 1)
    scores = (sample @ sample.T)[i, j]
    people = np.array([truth[p][1] for p in positions])
    same = people[i] == people[j]
    return {
        "sampled_faces": len(sample),
        "same_person": _distribution(scores[same]),
        "different_people": _distribution(scores[~same]),
    }


def _quality(groups, truth, photos):
    identities = Counter(k for k in truth if k is not None)
    fragments = Counter()
    majority = mixed = shared = matched = collisions = 0
    for group in groups:
        counts = Counter(truth[i] for i in group if truth[i] is not None)
        fragments.update(counts.keys())
        majority += max(counts.values(), default=0)
        mixed += len(counts) > 1
        collisions += len({photos[i] for i in group}) < len(group)
        n = sum(counts.values())
        shared += n * (n - 1) // 2
        matched += sum(v * (v - 1) // 2 for v in counts.values())
    possible = sum(v * (v - 1) // 2 for v in identities.values())
    return {
        "clusters": len(groups),
        "largest": max(map(len, groups), default=0),
        "same_photo_clusters": collisions,
        "mixed_named_clusters": mixed,
        "named_faces": sum(identities.values()),
        "identities": len(identities),
        "purity": majority / sum(identities.values()) if identities else None,
        "identities_with_multiple_faces": sum(n > 1 for n in identities.values()),
        "fragmented_identities": sum(n > 1 for n in fragments.values()),
        "named_pair_precision": matched / shared if shared else None,
        "named_pair_recall": matched / possible if possible else None,
    }


def _subgroups(group, indices, sims, compatible, limit):
    """Greedy strongest-edge merges, requiring every cross-pair to pass."""
    owner = {i: [i] for i in group}
    edges = [
        (float(score), i, int(j))
        for i in group
        for j, score in zip(indices[i], sims[i], strict=True)
        if j in owner and i != j
    ]
    for _, i, j in sorted(edges, reverse=True):
        left, right = owner[i], owner[j]
        if left is right or len(left) + len(right) > limit:
            continue
        if all(compatible(a, b) for a in left for b in right):
            left.extend(right)
            for pos in right:
                owner[pos] = left
    return [members for i, members in owner.items() if members[0] == i]


def _review_stats(groups, indices, sims, photos, similarity, floor, policy):
    blocked = Counter()
    eligible, split = [], []

    def compatible(i, j):
        return photos[i] != photos[j] and similarity(min(i, j), max(i, j)) >= floor

    for group in groups:
        if len(group) < 2:
            continue
        if len({photos[i] for i in group}) < len(group):
            reason = "same_photo"
        elif len(group) > policy.max_faces_per_group:
            reason = "oversized"
        elif not all(compatible(i, j) for n, i in enumerate(group) for j in group[:n]):
            reason = "weak_pair"
        else:
            if len(group) >= policy.review_min_photos:
                eligible.append(len(group))
            continue
        blocked[reason] += len(group)
        parts = _subgroups(group, indices, sims, compatible, policy.max_faces_per_group)
        split.extend(
            len(part) for part in parts if len(part) >= policy.review_min_photos
        )
    return {
        "floor": floor,
        "eligible_groups": len(eligible),
        "eligible_faces": sum(eligible),
        "blocked_faces": dict(blocked),
        "potential_subgroups": len(split),
        "potential_recovered_faces": sum(split),
        "largest_subgroup": max(split, default=0),
    }


def calibrate(conn, settings, space, edges, floors):
    if settings.clustering.algorithm != "chinese_whispers":
        raise ValueError("Edge calibration requires Chinese Whispers")
    policy = review.Policy.from_env(require_calibration=False)
    meta = crossref._load_face_meta(conn)
    # Sync and extraction can precede the first native review.
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    labels, native, excluded = pipeline._annotations(
        conn, settings, meta, review_tables=tables
    )
    excluded.update(nonfaces.assess(conn, settings, [space], meta)[1])
    data = pipeline._partition(
        conn, settings, [space], meta, excluded, review_tables=tables
    )
    ids, vectors, indices, sims = data
    truth = [labels.get(int(fid)) for fid in ids]
    photos = [meta[int(fid)]["photo_id"] for fid in ids]
    person_photos = crossref._load_person_photos(conn)

    @lru_cache(maxsize=4096)
    def evidence(i):
        face = review.ReviewFace(0, int(ids[i]), photos[i], None)
        return review._evidence(conn, face, space, None)

    @lru_cache(maxsize=100000)
    def similarity(i, j):
        a, b = evidence(i), evidence(j)
        if not a or a.keys() != b.keys():
            return -1.0
        return min(float(a[k] @ b[k]) for k in a)

    baseline = settings.clustering.edge_threshold
    sweeps = []
    for edge in sorted({baseline, *edges}):
        trial = settings.model_copy(deep=True)
        trial.clustering.edge_threshold = edge
        result = pipeline._match(
            conn, trial, data, meta, labels, native, set(), person_photos
        )
        groups = [c.members for c in result.clusters.values()]
        isolated = [g[0] for g in groups if len(g) == 1 and truth[g[0]] is None]
        nearest = [float(sims[i, 0]) for i in isolated if sims.shape[1]]
        unknown = [
            g
            for g in groups
            if all(
                truth[i] is None and int(ids[i]) not in result.predicted_person
                for i in g
            )
        ]
        sweeps.append(
            {
                "edge": edge,
                **_quality(groups, truth, photos),
                "isolated_unlabelled": len(isolated),
                "isolated_nearest_cosine": _distribution(nearest),
                "isolated_nearest_same_photo": sum(
                    int(photos[i] == photos[indices[i, 0]])
                    for i in isolated
                    if sims.shape[1]
                ),
                "review": [
                    _review_stats(
                        unknown, indices, sims, photos, similarity, floor, policy
                    )
                    for floor in sorted({review.REVIEW_COSINE, *floors})
                ],
            }
        )
    return {
        "space": space,
        "faces": len(ids),
        "baseline_edge": baseline,
        "baseline_review_floor": review.REVIEW_COSINE,
        "knn_k": settings.clustering.knn_k,
        "min_photos": policy.review_min_photos,
        "max_faces": policy.max_faces_per_group,
        "named_cosine": _similarities(vectors, truth),
        "metrics": sweeps,
    }


if __name__ == "__main__":
    settings = load_settings()
    if settings.database.backend != "sqlite":
        raise SystemExit("Clustering calibration requires a local SQLite database")
    uri = settings.storage.db_path.resolve().as_uri() + "?mode=ro"
    edges, floors = json.loads(sys.argv[1])
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        for space in settings.nas.spaces:
            report = calibrate(conn, settings, space, edges, floors)
            report["account"] = settings.storage.data_dir.name
            print(json.dumps(report, allow_nan=False), flush=True)
