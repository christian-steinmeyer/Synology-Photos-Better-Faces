"""Read-only comparison of size-qualified cores and one-pass face recovery."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from html import escape
from itertools import combinations

import numpy as np
from PIL import Image

from synopticon.cluster import graph

from . import (
    cluster_calibration,
    compare_clustering,
    face_validity,
    group_preview,
    recovery_feedback,
    subgroups,
)
from .native_review import Policy


@dataclass(frozen=True)
class Rules:
    min_core: int = 3
    min_support: int = 2
    min_pixels: int = 24
    min_photos: int = 8
    min_sharpness: float = 50
    min_contrast: float = 15
    core_floor: float = 0.55
    merge_floor: float = 0.50
    support: float = 0.45
    margin: float = 0.06


def _quality(root, fid):
    try:
        with Image.open(
            root / f"{fid % 256:02x}" / f"{fid}.jpg", formats=["JPEG"]
        ) as image:
            a = np.asarray(image.convert("L").resize((112, 112)), dtype=np.float32)[
                16:-16, 16:-16
            ]
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, None
    lap = a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2] - 4 * a[1:-1, 1:-1]
    return round(float(lap.var()), 2), round(float(a.std()), 2)


def _core_status(record, size, rules):
    if record["blocked"]:
        return record["blocked"]
    if record["pixels"] < size:
        return "below_core_size"
    if record["category"] != "accepted":
        return "questionable"
    if record["sharpness"] is None:
        return "missing_crop"
    if record["sharpness"] < rules.min_sharpness:
        return "low_sharpness"
    if record["contrast"] < rules.min_contrast:
        return "low_contrast"
    return "eligible"


def _merge(parts, indices, score, photos, limit, rules):
    """Join reciprocal best fragments once, with independent witnesses on both sides."""
    owner = {i: k for k, g in enumerate(parts) for i in g}
    pairs = {
        (min(k, owner[j]), max(k, owner[j]))
        for i, k in owner.items()
        for j in indices[i]
        if j in owner and owner[j] != k
    }
    choices = defaultdict(list)
    for a, b in sorted(pairs):
        left, right = parts[a], parts[b]
        if len(left) + len(right) > limit or len(
            {photos[i] for i in left + right}
        ) != len(left) + len(right):
            continue
        matrix = np.array([[score(i, j) for j in right] for i in left])
        if matrix.min() < 0.30:
            continue
        strength = min(sorted(matrix.max(axis=axis))[-2] for axis in (0, 1))
        if strength >= rules.merge_floor:
            choices[a].append((strength, b))
            choices[b].append((strength, a))
    best = {}
    for i, candidates in choices.items():
        candidates.sort(reverse=True)
        if len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= rules.margin:
            best[i] = candidates[0][1]
    result = []
    for i, g in enumerate(parts):
        j = best.get(i)
        if j is None or best.get(j) != i:
            result.append(g)
        elif i < j:
            result.append(g + parts[j])
    return result


def _cores(high, vectors, photos, score, k, limit, rules):
    if len(high) < rules.min_core:
        return []
    indices, sims = graph.knn_graph(vectors[high], k)

    def compatible(i, j):
        a, b = high[i], high[j]
        return photos[a] != photos[b] and score(a, b) >= rules.core_floor

    parts = subgroups.subdivide(
        range(len(high)), indices, sims, compatible, limit, min_edge=rules.core_floor
    )
    parts = [g for g in parts if len(g) >= 2]
    merged = _merge(
        parts,
        indices,
        lambda i, j: score(high[i], high[j]),
        [photos[i] for i in high],
        limit,
        rules,
    )
    return [[high[i] for i in g] for g in merged if len(g) >= rules.min_core]


def _expand(cores, neighbors, photos, score, records, limit, rules):
    owner = {i: n for n, g in enumerate(cores) for i in g}
    used = [{photos[i] for i in g} for g in cores]
    groups = [g.copy() for g in cores]
    reasons = {}
    notes = {}
    proposals = []
    for i, r in enumerate(records):
        if i in owner:
            notes[i] = "core"
            continue
        if r["blocked"]:
            reasons[i] = r["blocked"]
            continue
        candidates = {owner[j] for j in neighbors[i] if j in owner}
        if not candidates:
            reasons[i] = "no_core_neighbor"
            continue
        ranked = []
        for n in candidates:
            scores = sorted((score(i, j) for j in cores[n]), reverse=True)
            ranked.append((scores[rules.min_support - 1], n, scores[-1]))
        ranked.sort(reverse=True)
        strength, n, weakest = ranked[0]
        penalty = 0.10 if r["pixels"] < 40 else 0.05 if r["pixels"] < 60 else 0
        floor = rules.support + penalty + (0 if r["clean"] else 0.05)
        lead = strength - ranked[1][0] if len(ranked) > 1 else None
        notes[i] = (
            f"support {strength:.3f} required {floor:.3f} · weakest {weakest:.3f}"
        )
        if lead is not None:
            notes[i] += f" · lead {lead:.3f}"
        if strength < floor or weakest < 0.30:
            reasons[i] = "weak_support"
        elif lead is not None and lead < rules.margin:
            reasons[i] = "ambiguous"
        else:
            proposals.append((strength, i, n))
    for _, i, n in sorted(proposals, reverse=True):
        if photos[i] in used[n]:
            reasons[i] = "duplicate_photo"
        elif len(groups[n]) >= limit:
            reasons[i] = "group_limit"
        else:
            groups[n].append(i)
            used[n].add(photos[i])
    published = []
    for g in sorted(groups, key=len, reverse=True):
        if len(g) < rules.min_photos:
            reasons.update(dict.fromkeys(g, "too_few_photos"))
        else:
            published.append(g)
    return published, reasons, notes


def calibrate(conn, settings, space, core_sizes=(60, 80, 100, 120), **options):
    policy = Policy.from_env(require_calibration=False)
    limit = policy.max_faces_per_group
    cfg = settings.crossref
    options["min_photos"] = max(
        options.get("min_photos", 8),
        policy.review_min_photos,
        cfg.new_person_min_photos,
        cfg.new_person_min_faces,
    )
    rules = Rules(**options)
    criteria = face_validity.Criteria(min_score=0.60, max_nose_offset=0.50)
    meta, labels, _, data = cluster_calibration.load_partition(conn, settings, space)
    ids, vectors, indices, _ = data
    fids = list(map(int, ids))
    positions = {fid: i for i, fid in enumerate(fids)}
    photos = [meta[f]["photo_id"] for f in fids]
    score = subgroups.pair_scores(conn, ids, photos, space)
    root = settings.storage.crops_dir
    measured = {
        row["face_id"]: face_validity._measure(row, criteria)
        for row in conn.execute(
            """SELECT face_id,detector,x,y,w,h,det_score,det_score_secondary,landmarks
        FROM faces WHERE space=?""",
            (space,),
        )
        if row["face_id"] in positions
    }
    records = []
    for f in fids:
        r = measured[f]
        sharp, contrast = _quality(root, f)
        clean = (
            r["category"] == "accepted"
            and sharp is not None
            and sharp >= rules.min_sharpness
            and contrast >= rules.min_contrast
        )
        blocked = (
            "known"
            if f in labels
            else "invalid_geometry"
            if r["category"] == "rejected"
            else "too_small"
            if r["pixels"] < rules.min_pixels
            else None
        )
        r.update(sharpness=sharp, contrast=contrast, clean=clean, blocked=blocked)
        records.append(r)

    keep = np.array([r["category"] == "accepted" for r in records], dtype=bool)
    filtered = vectors[keep]
    neighbors = [set(row) for row in indices]
    baselines = []
    for partition in (
        data,
        (ids[keep], filtered, *graph.knn_graph(filtered, settings.clustering.knn_k)),
    ):
        _, groups, _ = face_validity._trial(
            conn, settings, space, partition, meta, labels, criteria, 2, limit
        )
        for g in groups:
            members = [positions[f] for f in g]
            for i in members:
                neighbors[i].update(members)
        baselines.append([g for g in groups if len(g) >= rules.min_photos])

    folder = settings.storage.data_dir
    refs = recovery_feedback.references(folder, space, meta)
    trials = {}
    views = {}
    known = [measured[f] for f in fids if f in labels]
    for size in core_sizes:
        eligibility = {f: _core_status(measured[f], size, rules) for f in fids}
        high = [i for i, f in enumerate(fids) if eligibility[f] == "eligible"]
        cores = _cores(
            high, vectors, photos, score, settings.clustering.knn_k, limit, rules
        )
        groups, reasons, notes = _expand(
            cores, neighbors, photos, score, records, limit, rules
        )
        outputs = [[fids[i] for i in g] for g in groups]
        losses = {fids[i]: why for i, why in reasons.items()}
        status = {fids[i]: f"group {n}" for n, g in enumerate(groups, 1) for i in g}
        status.update(losses)
        for i, note in notes.items():
            status[fids[i]] += " · " + note
        for f, reason in eligibility.items():
            if reason != "eligible" and reason != status[f]:
                status[f] += " · " + reason
        views[size] = outputs, status
        trials[size] = {
            "eligible_unknown": len(high),
            "established": len(cores),
            "known_core_quality": sum(
                r["clean"] and r["pixels"] >= size for r in known
            ),
            "groups": len(groups),
            "faces": sum(map(len, groups)),
            "contributors": sum(notes[i] != "core" for g in groups for i in g),
            "losses": dict(Counter(losses.values())),
            "group_stats": [
                {
                    "photos": len(g),
                    "core": sum(notes[i] == "core" for i in g),
                    "median_similarity": round(
                        float(np.median([score(i, j) for i, j in combinations(g, 2)])),
                        4,
                    ),
                }
                for g in groups
            ],
            **(
                recovery_feedback.evaluate(refs, outputs, losses, eligibility)
                if refs
                else {}
            ),
        }
    path = folder / f"spbf-recovery-{space}.html"
    if not refs:
        refs = {
            f"{s}-{i}": ("unrated", set(g))
            for s, gs in zip(("before", "after"), baselines, strict=True)
            for i, g in enumerate(gs, 1)
        }
    group_preview.write_private(path, _render, root, space, views, refs, measured, meta)
    return {
        "account": folder.name,
        "space": space,
        "parameters": {**asdict(rules), "max_faces": limit, "screen": asdict(criteria)},
        "known": len(known),
        "known_pass_geometry_and_size": sum(
            r["category"] != "rejected" and r["pixels"] >= rules.min_pixels
            for r in known
        ),
        "missing_crops": sum(r["sharpness"] is None for r in records),
        "trials": trials,
        "html": str(path),
    }


def _render(out, root, space, views, refs, records, meta):
    out.write(group_preview._HEADER.replace("Recovered groups", "Identity recovery"))
    out.write(
        f"<p>{escape(space)} · Shorter box side in original pixels</p></header><nav>"
    )
    for size, (groups, _) in views.items():
        out.write(f'<a href="#s{size}">{size} px · {len(groups)} groups</a>')
    out.write('<a href="#references">Reference groups</a></nav>')

    def show(f, details):
        if f not in records:
            out.write(f"<p>Face {f} outside current partition</p>")
            return
        r = records[f]
        caption = (
            face_validity._caption(r)
            + f" · Sharpness {r['sharpness']} · Contrast {r['contrast']} · {details}"
        )
        group_preview.figure(out, root, f, meta[f]["photo_id"], caption)

    for size, (groups, status) in views.items():
        out.write(f'<h2 id="s{size}">{size} px minimum core size</h2>')
        for n, g in enumerate(groups, 1):
            out.write(f"<article><h3>Group {n} · {len(g)} photos</h3><section>")
            for f in g:
                show(f, status[f])
            out.write('</section><a href="#top">Back to top ↑</a></article>')
    out.write('<h2 id="references">Reference groups</h2>')
    for key, (label, source) in refs.items():
        out.write(
            f"<article><h3>{key} · {escape(label)} · {len(source)} faces</h3><section>"
        )
        for f in sorted(source):
            show(
                f,
                " · ".join(
                    f"{size}px {status.get(f, 'absent')}"
                    for size, (_, status) in views.items()
                ),
            )
        out.write('</section><a href="#top">Back to top ↑</a></article>')
    out.write("</html>")


if __name__ == "__main__":
    compare_clustering.run_read_only(calibrate)
