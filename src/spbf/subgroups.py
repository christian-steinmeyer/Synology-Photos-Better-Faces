"""Shared clustering diagnostics for offline calibration and preview."""

from functools import lru_cache

from . import native_review as review


def pair_scores(conn, ids, photos, space):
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

    return similarity


def subdivide(group, indices, sims, compatible, limit, *, min_edge=-float("inf")):
    """Greedy strongest-edge merges, requiring every cross-pair to pass."""
    owner = {i: [i] for i in group}
    edges = [
        (float(score), i, int(j))
        for i in group
        for j, score in zip(indices[i], sims[i], strict=True)
        if j in owner and i != j and score >= min_edge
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
