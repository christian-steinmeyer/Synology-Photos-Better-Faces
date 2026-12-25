"""Read-only hybrid clustering trials on a shared account graph."""

import importlib
from collections import defaultdict
from html import escape
from itertools import combinations

from scipy.sparse.csgraph import connected_components

from synopticon.cluster import chinese_whispers

from . import cluster_calibration, group_preview, subgroups
from . import compare_clustering as comparison
from . import embedding_diagnostics as diagnostics
from .native_review import Policy


def _valid(group, photos, labels, limit):
    return (
        len(group) <= limit
        and len({photos[i] for i in group}) == len(group)
        and len({labels[i] for i in group if labels[i] is not None}) <= 1
    )


def _split(groups, indices, sims, photos, labels, score, limit, edge, core_floor):
    """Raise the link floor locally inside conflicts, leaving clean groups intact."""
    adjacency = chinese_whispers._build_adjacency(indices, sims, edge)

    def compatible(i, j):
        return (
            _valid([i, j], photos, labels, limit)
            and score(min(i, j), max(i, j)) >= core_floor
        )

    def visit(group, threshold):
        if _valid(group, photos, labels, limit):
            yield group
            return
        local = adjacency[group][:, group]
        while threshold < 1:
            threshold = min(1.0, round(threshold + 0.05, 6))
            local.data[local.data < threshold] = 0
            local.eliminate_zeros()
            n, components = connected_components(local, directed=False)
            if n == len(group):
                break
            if n > 1:
                parts = defaultdict(list)
                for i, c in zip(group, components, strict=True):
                    parts[c].append(i)
                for part in parts.values():
                    yield from visit(part, threshold)
                return
        # Tied edges can leave a clique intact or disconnect every vertex at once.
        yield from subgroups.subdivide(group, indices, sims, compatible, limit)

    return [part for group in groups for part in visit(group, edge)]


def _attach(
    groups,
    indices,
    photos,
    labels,
    score,
    limit,
    core_floor,
    support,
    pair_floor,
    margin,
):
    """Use the best mutually coherent representative pair per frozen group."""
    owner = {i: g for g, group in enumerate(groups) if len(group) > 1 for i in group}
    named = {
        g for g, group in enumerate(groups) if any(labels[i] is not None for i in group)
    }
    proposals = []
    for group in groups:
        if len(group) != 1 or labels[group[0]] is not None:
            continue
        i = group[0]
        candidates = defaultdict(list)
        for j in indices[i].tolist():
            if j in owner:
                value = score(min(i, j), max(i, j))
                if value >= pair_floor:
                    candidates[owner[j]].append((value, j))
        ranked = []
        for g, neighbours in candidates.items():
            pairs = (
                ((sa + sb) / 2, a, b)
                for (sa, a), (sb, b) in combinations(neighbours, 2)
                if score(min(a, b), max(a, b)) >= core_floor
            )
            best = max(pairs, default=None)
            if best is not None:
                ranked.append((best[0], g, best[1:]))
        if not ranked:
            continue
        ranked.sort(reverse=True)
        mean, g, reps = ranked[0]
        rival = ranked[1][0] if len(ranked) > 1 else None
        if (
            g in named
            or mean < support
            or (rival is not None and (mean <= rival or mean - rival < margin))
        ):
            continue
        proposals.append((-mean, i, g, reps, rival))
    result = [list(group) for group in groups]
    additions = {}
    for negative, i, g, reps, rival in sorted(proposals):
        if len(result[g]) >= limit or any(photos[j] == photos[i] for j in result[g]):
            continue
        result[g].append(i)
        additions[i] = (-negative, reps, rival)
    return [g for g in result if g[0] not in additions], additions


def _changes(before, after, photos, truth, limit):
    singles = {g[0] for g in before if len(g) == 1}
    remaining = {g[0] for g in after if len(g) == 1}
    owner = {i: n for n, g in enumerate(after) for i in g}
    clean = [g for g in before if len(g) > 1 and _valid(g, photos, truth, limit)]
    return {
        "baseline_singletons_grouped": len(singles - remaining),
        "unlabelled_singletons_grouped": sum(
            truth[i] is None for i in singles - remaining
        ),
        "new_singletons": len(remaining - singles),
        "new_unlabelled_singletons": sum(truth[i] is None for i in remaining - singles),
        "net_grouped_faces": len(singles) - len(remaining),
        "clean_groups": len(clean),
        "clean_groups_kept_together": sum(
            len({owner[i] for i in g}) == 1 for g in clean
        ),
        "clean_groups_unchanged": sum(
            len({owner[i] for i in g}) == 1 and len(after[owner[g[0]]]) == len(g)
            for g in clean
        ),
    }


def _render(out, root, space, ids, photos, previews, suspects, rows, sims):
    out.write(group_preview._HEADER)
    out.write(
        f"<p>{escape(space)} · Hybrid experiments · Each edge is a separate alternative.</p></header><nav>"
    )
    for n, (edge, groups, _, _, _) in enumerate(previews):
        out.write(f'<a href="#e{n}">Edge {edge} · {len(groups)} groups</a>')
    out.write('<a href="#inspect">Detection sample</a></nav>')
    for n, (edge, groups, added, baseline, split) in enumerate(previews):
        out.write(f'<h2 id="e{n}">Edge {edge} · Unnamed groups</h2>')
        if not groups:
            out.write("<p>No new groups or attachments.</p>")
        for k, g in enumerate(groups, 1):
            out.write(f"<article><h3>Group {k} · {len(g)} faces</h3><section>")
            for i in g:
                note = "Subdivision" if i in split else "Original group"
                if i in added:
                    mean, (a, b), rival = added[i]
                    lead = f"{mean - rival:.3f}" if rival is not None else "no rival"
                    note = f"Added · Support {mean:.3f} from faces {ids[a]} and {ids[b]} · Lead {lead}"
                    if i in baseline:
                        note += " · Previously isolated"
                group_preview.figure(out, root, int(ids[i]), photos[i], note)
            out.write('</section><a href="#top">Back to top ↑</a></article>')
    out.write(
        '<h2 id="inspect">Detection sample</h2><p>Isolated at every edge, ranked by low detector confidence among weak matches. These are unverified.</p><section>'
    )
    for i in suspects:
        group_preview.figure(
            out,
            root,
            int(ids[i]),
            photos[i],
            f"{rows[i]['pixels']} px · Detection {rows[i]['det_score']:.3f} · Nearest {sims[i, 0]:.3f}",
        )
    out.write("</section></html>")


def compare(
    conn,
    settings,
    space,
    edges=(0.4, 0.5),
    support=0.36,
    pair_floor=0.30,
    margin=0.06,
    core_floor=0.50,
):
    meta, labels, _, data = cluster_calibration.load_partition(conn, settings, space)
    ids, vectors, indices, sims = data
    truth = [labels.get(int(fid)) for fid in ids]
    photos = [meta[int(fid)]["photo_id"] for fid in ids]
    blind = [None] * len(ids)
    policy = Policy.from_env(require_calibration=False)
    limit = policy.max_faces_per_group
    cfg = settings.clustering
    embedding, disagreement = diagnostics.embeddings(
        conn, settings, space, ids, vectors, truth
    )
    rows = diagnostics.detections(conn, space, ids)

    def cohort(members):
        return diagnostics.cohort(members, rows, indices, sims, photos, disagreement)

    density = {}
    try:
        importlib.import_module("hdbscan")
        hdb, metrics = comparison._benchmark(
            lambda: comparison._density(indices, sims, settings, density), truth, photos
        )
        density.update(metrics)
    except (ImportError, ValueError) as exc:
        density["unavailable"] = str(exc)
        hdb = None
    previews = []
    trials = []
    unnamed = {i for i, x in enumerate(truth) if x is None}
    always = unnamed.copy()
    baselines = {}
    for edge in sorted(set(edges)):

        def baseline(edge=edge):
            return comparison._partition(
                chinese_whispers.chinese_whispers(
                    indices,
                    sims,
                    edge_threshold=edge,
                    iterations=cfg.cw_iterations,
                    seed=cfg.seed,
                )
            )

        groups, base = comparison._benchmark(baseline, truth, photos)
        baselines[edge] = groups, base

    for edge, (groups, base) in baselines.items():
        singles = {g[0] for g in groups if len(g) == 1}
        isolated = singles & unnamed
        always.intersection_update(isolated)

        def trial(anchors, groups=groups, edge=edge):
            score = subgroups.pair_scores(conn, ids, photos, space)
            parts = _split(
                groups, indices, sims, photos, anchors, score, limit, edge, core_floor
            )
            return _attach(
                parts,
                indices,
                photos,
                anchors,
                score,
                limit,
                core_floor,
                support,
                pair_floor,
                margin,
            )

        result, metrics = comparison._benchmark(lambda: trial(blind)[0], truth, photos)
        metrics["seconds_including_baseline"] = metrics["seconds"] + base["seconds"]
        anchored, added = trial(truth)
        split = {i for g in groups if not _valid(g, photos, truth, limit) for i in g}
        visible = [
            g
            for g in anchored
            if len(g) >= policy.review_min_photos
            and all(i in unnamed for i in g)
            and any(i in added or i in split for i in g)
        ]
        visible.sort(key=lambda g: (not any(i in added for i in g), -len(g)))
        previews.append((edge, visible, added, singles, split))
        trials.append(
            {
                "edge": edge,
                "chinese_whispers": base,
                "hybrid_blind": metrics,
                "versus_baselines": {
                    str(e): _changes(before, result, photos, truth, limit)
                    for e, (before, _) in baselines.items()
                },
                "hdbscan_changes": _changes(groups, hdb, photos, truth, limit)
                if hdb is not None
                else None,
                "isolated_unnamed": cohort(isolated),
                "grouped_unnamed": cohort(unnamed - isolated),
                "unnamed_preview": {
                    "groups": len(visible),
                    "faces": sum(map(len, visible)),
                    "attachments": sum(i in added for g in visible for i in g),
                    "baseline_singletons_grouped": sum(
                        i in singles for g in visible for i in g
                    ),
                },
            }
        )
    suspects = sorted(
        (i for i in always if sims.shape[1] and sims[i, 0] < pair_floor),
        key=lambda i: (rows[i]["det_score"], rows[i]["pixels"], i),
    )[:50]
    path = settings.storage.data_dir / f"spbf-hybrid-{space}.html"
    group_preview.write_private(
        path,
        _render,
        settings.storage.crops_dir,
        space,
        ids,
        photos,
        previews,
        suspects,
        rows,
        sims,
    )
    return {
        "account": settings.storage.data_dir.name,
        "space": space,
        "faces": len(ids),
        "parameters": {
            "support": support,
            "pair_floor": pair_floor,
            "core_floor": core_floor,
            "margin": margin,
            "max_faces": limit,
            "min_photos": policy.review_min_photos,
            "knn_k": cfg.knn_k,
            "seed": cfg.seed,
            "iterations": cfg.cw_iterations,
            "hdbscan_min_size": cfg.min_cluster_size,
        },
        "embeddings": embedding,
        "hdbscan": density,
        "trials": trials,
        "always_isolated_unnamed": cohort(always),
        "detection_sample": len(suspects),
    }


if __name__ == "__main__":
    comparison.run_read_only(compare)
