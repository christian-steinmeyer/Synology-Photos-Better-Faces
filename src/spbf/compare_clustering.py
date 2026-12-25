"""Offline comparison on one shared, pre-cleanup neighbour graph per space."""

import importlib
import json
import sqlite3
import sys
import tracemalloc
from collections import Counter, defaultdict, deque
from contextlib import closing
from html import escape
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy import sparse

from synopticon.cluster import chinese_whispers, crossref, hdbscan_alt
from synopticon.config import load_settings

from . import cluster_calibration as calibration
from . import group_preview, subgroups
from .native_review import Policy


def _partition(labels):
    groups = defaultdict(list)
    for i, label in enumerate(crossref._relabel_contiguous(labels)):
        groups[int(label)].append(i)
    return list(groups.values())


def _density(indices, sims, settings, diagnostics):
    """Peel the reciprocal graph to its k-core before sparse HDBSCAN."""
    graph = hdbscan_alt._build_distance(indices, sims)
    minimum = max(2, settings.clustering.min_cluster_size)
    degree = np.diff(graph.indptr).copy()
    queue = deque(np.flatnonzero(degree < minimum))
    while queue:
        i = queue.popleft()
        for j in graph.indices[graph.indptr[i] : graph.indptr[i + 1]]:
            degree[j] -= 1
            if degree[j] == minimum - 1:
                queue.append(j)
    keep = degree >= minimum
    diagnostics["pruned_as_noise"] = int((~keep).sum())
    labels = np.full(len(indices), -1, dtype=int)
    if keep.any():
        remap = np.full(len(indices), -1, dtype=int)
        remap[keep] = np.arange(keep.sum())
        rows = indices[keep]
        mapped = np.where(rows < 0, -1, remap[rows])
        labels[keep] = hdbscan_alt.cluster_hdbscan(mapped, sims[keep], settings)
    diagnostics["noise_faces"] = int((labels < 0).sum())
    return _partition(labels)


def _mutual(indices):
    n, k = indices.shape
    rows = np.repeat(np.arange(n), k)
    cols = indices.ravel()
    valid = cols >= 0
    graph = sparse.csr_matrix(
        (np.ones(valid.sum(), dtype=bool), (rows[valid], cols[valid])), shape=(n, n)
    )
    result = indices.copy()
    if valid.any():
        reciprocal = np.asarray(graph[cols[valid], rows[valid]]).ravel()
        result.flat[np.flatnonzero(valid)[~reciprocal]] = -1
    return result


def _cores(indices, sims, photos, anchors, score, edge, limit):
    def compatible(i, j):
        if photos[i] == photos[j]:
            return False
        if (
            anchors[i] is not None
            and anchors[j] is not None
            and anchors[i] != anchors[j]
        ):
            return False
        return score(min(i, j), max(i, j)) >= edge

    return subgroups.subdivide(
        range(len(photos)), indices, sims, compatible, limit, min_edge=edge
    )


def _extend(
    cores, indices, photos, score, limit, support, pair_floor, margin, anchors=None
):
    """Rank against frozen cores. An attachment cannot provide support for another."""
    owner = {i: g for g, group in enumerate(cores) if len(group) >= 2 for i in group}
    proposals = []
    for group in cores:
        if len(group) != 1:
            continue
        i = group[0]
        if anchors is not None and anchors[i] is not None:
            continue
        evidence = defaultdict(list)
        for j in indices[i]:
            if j in owner:
                evidence[owner[j]].append(score(min(i, int(j)), max(i, int(j))))
        ranked = []
        for g, values in evidence.items():
            best = sorted(values, reverse=True)[:3]
            ranked.append((sum(best) / len(best), g, len(best)))
        if not ranked:
            continue
        ranked.sort(reverse=True)
        mean, g, votes = ranked[0]
        rival = ranked[1][0] if len(ranked) > 1 else None
        if anchors is not None and any(anchors[j] is not None for j in cores[g]):
            continue
        if votes < 2 or mean < support:
            continue
        if rival is not None and (mean <= rival or mean - rival < margin):
            continue
        proposals.append((-mean, i, g, rival, votes))

    groups = [list(group) for group in cores]
    attached = {}
    for negative_mean, i, g, rival, votes in sorted(proposals):
        if len(groups[g]) >= limit:
            continue
        if all(
            photos[i] != photos[j] and score(min(i, j), max(i, j)) >= pair_floor
            for j in groups[g]
        ):
            groups[g].append(i)
            attached[i] = (-negative_mean, rival, votes)
    return [g for g in groups if g[0] not in attached], attached


def _metrics(groups, truth, photos):
    sizes = Counter(map(len, groups))
    totals = Counter(x for x in truth if x is not None)
    matched = Counter()
    for group in groups:
        counts = Counter(truth[i] for i in group if truth[i] is not None)
        for key, n in counts.items():
            matched[key] += n * (n - 1) // 2
    recalls = [matched[key] / (n * (n - 1) // 2) for key, n in totals.items() if n > 1]
    return {
        **calibration._quality(groups, truth, photos),
        "singletons": sizes[1],
        "isolated_unlabelled": sum(len(g) == 1 and truth[g[0]] is None for g in groups),
        "grouped_faces": len(truth) - sizes[1],
        "size_histogram": dict(sorted(sizes.items())),
        "per_identity_recall": recalls,
        "per_identity_face_counts": [n for n in totals.values() if n > 1],
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
    }


def _benchmark(run, truth, photos):
    tracemalloc.start()
    try:
        start = perf_counter()
        groups = run()
        seconds = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return groups, {
        **_metrics(groups, truth, photos),
        "seconds": seconds,
        "peak_traced_bytes": peak,
    }


def compare(
    conn, settings, space, edge=None, support=0.45, pair_floor=0.40, margin=0.08
):
    meta, labels, _, data = calibration.load_partition(conn, settings, space)
    ids, _, indices, sims = data
    truth = [labels.get(int(fid)) for fid in ids]
    photos = [meta[int(fid)]["photo_id"] for fid in ids]
    cfg = settings.clustering
    if edge is None:
        edge = cfg.edge_threshold
    policy = Policy.from_env(require_calibration=False)
    limit = policy.max_faces_per_group
    blind = [None] * len(ids)

    def whispers(neighbours):
        return _partition(
            chinese_whispers.chinese_whispers(
                neighbours,
                sims,
                edge_threshold=edge,
                iterations=cfg.cw_iterations,
                seed=cfg.seed,
            )
        )

    def constrained(anchors, extend):
        score = subgroups.pair_scores(conn, ids, photos, space)
        groups = _cores(indices, sims, photos, anchors, score, edge, limit)
        if not extend:
            return groups
        return _extend(
            groups, indices, photos, score, limit, support, pair_floor, margin
        )[0]

    density = {}
    methods = {
        "chinese_whispers": lambda: whispers(indices),
        "mutual_knn": lambda: whispers(_mutual(indices)),
        "constrained": lambda: constrained(blind, False),
        "two_stage": lambda: constrained(blind, True),
        "hdbscan": lambda: _density(indices, sims, settings, density),
    }
    metrics = {}
    baseline = set()
    for name, run in methods.items():
        try:
            if name == "hdbscan":
                # Exclude the lazy sklearn import from algorithm time and memory.
                importlib.import_module("hdbscan")
            groups, result = _benchmark(run, truth, photos)
        except (ValueError, ImportError) as exc:
            if name != "hdbscan":
                raise
            metrics[name] = {"unavailable": str(exc)}
            continue
        singles = {g[0] for g in groups if len(g) == 1}
        if name == "chinese_whispers":
            baseline = singles
        result["baseline_singletons_grouped"] = len(baseline - singles)
        result["unlabelled_singletons_grouped"] = sum(
            truth[i] is None for i in baseline - singles
        )
        result["new_singletons"] = len(singles - baseline)
        if name == "hdbscan":
            result.update(density)
        metrics[name] = result

    # Use known identities only in this separate, unscored preview.
    score = subgroups.pair_scores(conn, ids, photos, space)
    cores = _cores(indices, sims, photos, truth, score, edge, limit)
    # Leave named identities to the existing assignment pipeline.
    groups, attached = _extend(
        cores, indices, photos, score, limit, support, pair_floor, margin, truth
    )
    recovered = [
        g
        for g in groups
        if len(g) >= policy.review_min_photos
        and all(truth[i] is None for i in g)
        and any(i in attached or i in baseline for i in g)
    ]
    recovered.sort(key=lambda g: (-len(g), min(g)))
    path = settings.storage.data_dir / f"spbf-comparison-{space}.html"
    group_preview.write_private(
        path,
        _render,
        settings.storage.crops_dir,
        space,
        recovered,
        ids,
        photos,
        attached,
        baseline,
        score,
    )
    return {
        "account": settings.storage.data_dir.name,
        "space": space,
        "faces": len(ids),
        "parameters": {
            "edge": edge,
            "support": support,
            "pair_floor": pair_floor,
            "margin": margin,
            "max_faces": limit,
            "min_photos": policy.review_min_photos,
            "knn_k": cfg.knn_k,
            "seed": cfg.seed,
            "iterations": cfg.cw_iterations,
            "hdbscan_min_size": cfg.min_cluster_size,
        },
        "blind": metrics,
        "unnamed_preview": {
            "groups": len(recovered),
            "faces": sum(map(len, recovered)),
            "attachments": sum(i in attached for g in recovered for i in g),
            "baseline_singletons_grouped": sum(
                i in baseline for g in recovered for i in g
            ),
        },
    }


def _render(out, root, space, groups, ids, photos, attached, baseline, score):
    out.write(group_preview._HEADER)
    out.write(
        f"<p>{escape(space)} · Two-stage clustering · {len(groups)} unnamed groups</p></header>"
    )
    out.write(
        "<p>Known identities were used to constrain the initial groups. A baseline singleton was alone in Chinese Whispers. Support is the mean across the strongest core neighbours.</p>"
    )
    if not groups:
        out.write("<p>No newly grouped faces.</p>")
    for index, g in enumerate(groups, 1):
        minimum = min(score(i, j) for i, j in combinations(sorted(g), 2))
        out.write(
            f"<article><h3>Group {index} · {len(g)} faces · Minimum {minimum:.4f}</h3><section>"
        )
        for i in g:
            caption = "Core"
            if i in attached:
                mean, rival, votes = attached[i]
                lead = f"{mean - rival:.3f}" if rival is not None else "no rival"
                caption = f"Added · Support {mean:.3f} ({votes} votes) · Lead {lead}"
            if i in baseline:
                caption += " · Baseline singleton"
            group_preview.figure(out, root, int(ids[i]), photos[i], caption)
        out.write('</section><a href="#top">Back to top ↑</a></article>')
    out.write("</html>")


def run_read_only(experiment):
    settings = load_settings()
    if settings.database.backend != "sqlite":
        raise SystemExit("Clustering comparison requires a local SQLite database")
    options = json.loads(sys.argv[1])
    uri = settings.storage.db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        for space in settings.nas.spaces:
            print(
                json.dumps(
                    experiment(conn, settings, space, **options), allow_nan=False
                ),
                flush=True,
            )


if __name__ == "__main__":
    run_read_only(compare)
