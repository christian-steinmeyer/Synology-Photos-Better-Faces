"""Aggregate detection and original embedding evidence for the comparison cohort."""

from collections import Counter, defaultdict

import numpy as np

from synopticon.cluster import graph

from .cluster_calibration import _distribution, _similarities


def _retrieval(matrices, vectors, truth):
    """Leave one labelled face out, comparing fusion rules on identical probes."""
    sample = [i for i, label in enumerate(truth) if label is not None]
    if len(sample) > 1024:
        sample = np.random.default_rng(42).choice(sample, 1024, replace=False).tolist()
    counts = Counter(truth[i] for i in sample)
    probes = [i for i, pos in enumerate(sample) if counts[truth[pos]] > 1]

    def hits(scores):
        np.fill_diagonal(scores, -np.inf)
        return sum(
            all(
                truth[sample[i]] == truth[sample[j]]
                for j in np.flatnonzero(scores[i] == scores[i].max())
            )
            for i in probes
        )

    x = vectors[sample]
    result = {
        "sample": len(sample),
        "probes": len(probes),
        "configured_hits": hits(x @ x.T),
        "model_hits": {},
    }
    if matrices:
        total = np.zeros((len(sample), len(sample)), dtype=np.float32)
        weakest = np.full_like(total, np.inf)
        for model, matrix in matrices.items():
            block = matrix[sample]
            scores = block @ block.T
            total += scores
            np.minimum(weakest, scores, out=weakest)
            result["model_hits"][model] = hits(scores)
        result["equal_weight_hits"] = hits(total)
        result["minimum_cosine_hits"] = hits(weakest)
    return result


def embeddings(conn, settings, space, ids, vectors, truth):
    positions = {int(fid): i for i, fid in enumerate(ids)}
    matrices = {}
    versions = defaultdict(Counter)
    for row in conn.execute(
        """
        SELECT e.face_id, e.model, e.model_version, e.vec, e.dim FROM embeddings e
        JOIN faces f ON f.face_id=e.face_id WHERE f.space=? AND e.variant='orig'
    """,
        (space,),
    ):
        i = positions.get(row["face_id"])
        if i is None:
            continue
        model = row["model"]
        if model not in matrices:
            matrices[model] = np.zeros((len(ids), row["dim"]), dtype=np.float32)
        matrices[model][i] = np.frombuffer(row["vec"], dtype=np.float32)
        versions[model][str(row["model_version"])] += 1
    results = {}
    neighbours = []
    for model, matrix in matrices.items():
        norms = np.linalg.norm(matrix, axis=1)
        valid = np.isfinite(norms) & (norms > 0)
        matrix[~valid] = 0
        matrix[valid] /= norms[valid, None]
        top, scores = graph.knn_graph(matrix, 1)
        if top.size:
            neighbours.append(top[:, 0])
        results[model] = {
            "weight": float(settings.clustering.fusion_weights.get(model, 1)),
            "versions": dict(versions[model]),
            "invalid": int((~valid).sum()),
            "nearest": _distribution(scores.ravel()),
            "labelled_pairs": _similarities(matrix, truth),
        }
    report = {"models": results, "configured": _similarities(vectors, truth)}
    if len(matrices) > 1:
        equal = graph._l2_normalize(np.concatenate(list(matrices.values()), axis=1))
        report["equal_weights"] = _similarities(equal, truth)
        report["equal_weights_nearest"] = _distribution(
            graph.knn_graph(equal, 1)[1].ravel()
        )
    disagreement = set()
    if len(neighbours) > 1:
        disagreement = set(
            np.flatnonzero(np.any(np.array(neighbours) != neighbours[0], axis=0))
        )
    report["labelled_retrieval"] = _retrieval(matrices, vectors, truth)
    return report, disagreement


def detections(conn, space, ids):
    rows = {
        r["face_id"]: r
        for r in conn.execute(
            "SELECT face_id, min(w,h) AS pixels, det_score, detector FROM faces WHERE space=?",
            (space,),
        )
    }
    return [rows[int(fid)] for fid in ids]


def cohort(members, rows, indices, sims, photos, disagreement):
    return {
        "faces": len(members),
        "detectors": dict(Counter(rows[i]["detector"] for i in members)),
        "short_side_px": _distribution([rows[i]["pixels"] for i in members]),
        "detection_score": _distribution([rows[i]["det_score"] for i in members]),
        "nearest_cosine": _distribution([sims[i, 0] for i in members if sims.shape[1]]),
        "nearest_same_photo": sum(
            photos[i] == photos[indices[i, 0]] for i in members if sims.shape[1]
        ),
        "different_model_neighbours": len(disagreement.intersection(members)),
    }
