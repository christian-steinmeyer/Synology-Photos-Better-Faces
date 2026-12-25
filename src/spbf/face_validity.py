"""Offline screening of detections before hybrid unknown-person discovery."""

import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from html import escape

import numpy as np

from synopticon.cluster import chinese_whispers, graph

from . import cluster_calibration, compare_clustering, group_preview, hybrid, subgroups
from .native_review import Policy

CATEGORIES = ("accepted", "questionable", "rejected")


@dataclass(frozen=True)
class Criteria:
    edge: float = 0.50
    core_floor: float = 0.50
    support: float = 0.36
    pair_floor: float = 0.30
    margin: float = 0.06
    min_score: float = 0.75
    min_secondary: float = 0.45
    min_pixels: int = 40
    min_eye_ratio: float = 0.20
    max_nose_offset: float = 0.35
    allow_single_detector: bool = False


def _measure(row, criteria):
    """Project landmarks onto the eye line and its normal to allow camera roll."""
    reasons = []
    invalid = []
    detector = row["detector"]
    primary = row["det_score"]
    secondary = row["det_score_secondary"]
    pixels = min(row["w"], row["h"])
    if pixels < criteria.min_pixels:
        reasons.append("small_box")
    if primary is None or not criteria.min_score <= primary <= 1:
        reasons.append("weak_primary")
    if detector == "merged":
        if secondary is None or not criteria.min_secondary <= secondary <= 1:
            reasons.append("weak_secondary")
    elif detector != "scrfd" or not criteria.allow_single_detector:
        reasons.append("no_detector_agreement")

    eye_ratio = offset = nose_height = None
    raw = row["landmarks"]
    if not isinstance(raw, bytes) or len(raw) != 40:
        reasons.append("missing_landmarks")
    else:
        points = np.frombuffer(raw, dtype=np.float32).reshape(5, 2).astype(float)
        if not np.isfinite(points).all():
            reasons.append("invalid_landmark_data")
        elif pixels <= 0:
            invalid.append("invalid_box")
        else:
            left, right, nose, mouth_left, mouth_right = points
            axis = right - left
            span = float(np.linalg.norm(axis))
            eye_ratio = span / row["w"]
            if span == 0:
                invalid.append("coincident_eyes")
            else:
                center = (left + right) / 2
                normal = np.array([-axis[1], axis[0]])
                height = float(((mouth_left + mouth_right) / 2 - center) @ normal)
                offset = abs(float((nose - center) @ axis)) / (span * span)
                if height <= 0 or (mouth_right - mouth_left) @ axis <= 0:
                    invalid.append("inverted_landmarks")
                else:
                    nose_height = float((nose - center) @ normal) / height
                    if not 0 < nose_height < 1:
                        invalid.append("nose_outside_eye_mouth_interval")
                if eye_ratio < criteria.min_eye_ratio:
                    reasons.append("narrow_eye_spacing")
                if offset > criteria.max_nose_offset:
                    reasons.append("off_center_nose")
            if np.any(
                (points < [row["x"], row["y"]])
                | (points > [row["x"] + row["w"], row["y"] + row["h"]])
            ):
                reasons.append("landmark_outside_box")
    return {
        "category": "rejected"
        if invalid
        else "questionable"
        if reasons
        else "accepted",
        "reasons": invalid + reasons,
        "detector": detector,
        "pixels": pixels,
        "primary": primary,
        "secondary": secondary,
        "eye_ratio": eye_ratio,
        "nose_offset": offset,
        "nose_height": nose_height,
    }


def _counts(records, known):
    def stats(subset):
        return {"faces": len(subset), "known_faces": len(known.intersection(subset))}

    categories = {}
    for category in CATEGORIES:
        subset = {fid for fid, r in records.items() if r["category"] == category}
        categories[category] = stats(subset)
    detectors = {}
    for detector in sorted({r["detector"] for r in records.values()}):
        subset = {fid for fid, r in records.items() if r["detector"] == detector}
        detectors[detector] = {
            **stats(subset),
            "categories": dict(Counter(records[f]["category"] for f in subset)),
        }
    reasons = {
        reason: stats({f for f, r in records.items() if reason in r["reasons"]})
        for reason in sorted(
            {reason for r in records.values() for reason in r["reasons"]}
        )
    }
    return {
        "categories": categories,
        "detectors": detectors,
        "reasons": reasons,
        "known_faces": len(known),
        "known_excluded": len(known) - categories["accepted"]["known_faces"],
    }


def _trial(conn, settings, space, data, meta, labels, criteria, minimum, limit):
    ids, _, indices, sims = data
    truth = [labels.get(int(fid)) for fid in ids]
    photos = [meta[int(fid)]["photo_id"] for fid in ids]
    cfg = settings.clustering
    initial = compare_clustering._partition(
        chinese_whispers.chinese_whispers(
            indices,
            sims,
            edge_threshold=criteria.edge,
            iterations=cfg.cw_iterations,
            seed=cfg.seed,
        )
    )
    score = subgroups.pair_scores(conn, ids, photos, space)
    parts = hybrid._split(
        initial,
        indices,
        sims,
        photos,
        truth,
        score,
        limit,
        criteria.edge,
        criteria.core_floor,
    )
    groups, added = hybrid._attach(
        parts,
        indices,
        photos,
        truth,
        score,
        limit,
        criteria.core_floor,
        criteria.support,
        criteria.pair_floor,
        criteria.margin,
    )
    split = {
        i for g in initial if not hybrid._valid(g, photos, truth, limit) for i in g
    }
    unnamed = [
        g for g in groups if len(g) >= minimum and all(truth[i] is None for i in g)
    ]
    changed = [g for g in unnamed if any(i in split or i in added for i in g)]
    report = {
        "input_faces": len(ids),
        "singletons": sum(len(g) == 1 for g in groups),
        "unnamed_groups": len(unnamed),
        "unnamed_faces": sum(map(len, unnamed)),
        "hybrid_preview_groups": len(changed),
        "hybrid_preview_faces": sum(map(len, changed)),
        "attachments": sum(i in added for g in unnamed for i in g),
        "group_sizes": dict(Counter(map(len, unnamed))),
    }
    return (
        report,
        [[int(ids[i]) for i in g] for g in sorted(unnamed, key=len, reverse=True)],
        {int(ids[i]) for i in added},
    )


def calibrate(conn, settings, space, sample_size=60, **options):
    criteria = Criteria(**options)
    policy = Policy.from_env(require_calibration=False)
    minimum = max(
        policy.review_min_photos,
        settings.crossref.new_person_min_photos,
        settings.crossref.new_person_min_faces,
    )
    meta, labels, _, data = cluster_calibration.load_partition(conn, settings, space)
    ids, vectors, _, _ = data
    cohort = set(map(int, ids))
    known = cohort.intersection(labels)
    records = {
        row["face_id"]: _measure(row, criteria)
        for row in conn.execute(
            """SELECT face_id,detector,x,y,w,h,det_score,det_score_secondary,landmarks
           FROM faces WHERE space=?""",
            (space,),
        )
        if row["face_id"] in cohort
    }
    keep = np.array(
        [records[int(fid)]["category"] == "accepted" for fid in ids], dtype=bool
    )

    def trial(partition):
        return _trial(
            conn,
            settings,
            space,
            partition,
            meta,
            labels,
            criteria,
            minimum,
            policy.max_faces_per_group,
        )

    before = trial(data)
    if keep.all():
        after = before
    else:
        retained = vectors[keep]
        filtered = (
            ids[keep],
            retained,
            *graph.knn_graph(retained, settings.clustering.knn_k),
        )
        after = trial(filtered)
    counts = _counts(records, known)
    prior = {fid: records[fid] for group in before[1] for fid in group}
    remaining = {fid for group in after[1] for fid in group}
    excluded_known = sorted(
        fid for fid in known if records[fid]["category"] != "accepted"
    )
    path = settings.storage.data_dir / f"spbf-validity-{space}.html"
    parameters = {
        **asdict(criteria),
        "min_photos": minimum,
        "max_faces": policy.max_faces_per_group,
        "sample_size": sample_size,
    }
    group_preview.write_private(
        path,
        _render,
        settings.storage.crops_dir,
        space,
        parameters,
        records,
        known,
        meta,
        before,
        after,
        excluded_known,
    )
    return {
        "account": settings.storage.data_dir.name,
        "space": space,
        "parameters": parameters,
        **counts,
        "before": before[0],
        "after": after[0],
        "before_group_members": _counts(prior, set()),
        "retained_in_unnamed_groups": len(remaining.intersection(prior)),
        "new_to_unnamed_groups": len(remaining.difference(prior)),
    }


def _caption(record):
    def fmt(x):
        return f"{x:.3f}" if x is not None and math.isfinite(x) else "—"

    return (
        f"{record['category']} · {record['detector']} · {record['pixels']:.0f} px · "
        f"Primary {fmt(record['primary'])} · Secondary {fmt(record['secondary'])} · "
        f"Eye ratio {fmt(record['eye_ratio'])} · Nose offset {fmt(record['nose_offset'])} · "
        f"Nose height {fmt(record['nose_height'])} · "
        + ", ".join(record["reasons"]).replace("_", " ")
    )


def _render(
    out, root, space, parameters, records, known, meta, before, after, excluded_known
):
    out.write(group_preview._HEADER.replace("Recovered groups", "Face validity"))
    out.write(
        f"<p>{escape(space)} · {len(records)} detections · {parameters['min_photos']} photos minimum</p></header>"
    )
    out.write(
        "<nav>"
        + "".join(
            f'<a href="#{key}">{key.title()}</a>'
            for key in ("after", "before", "known", *CATEGORIES)
        )
        + "</nav>"
    )
    out.write(
        "<p>Only accepted faces enter the filtered comparison. Geometry flags are estimates. "
        "Nose offset is measured in eye spans. Nose height is the fraction from eyes to mouth.</p>"
    )
    out.write(
        "<p>"
        + escape(
            " · ".join(f"{k.replace('_', ' ')} {v}" for k, v in parameters.items())
        )
        + "</p>"
    )

    def show(fid, added=False):
        note = ("Known · " if fid in known else "") + ("Added · " if added else "")
        group_preview.figure(
            out, root, fid, meta[fid]["photo_id"], note + _caption(records[fid])
        )

    for key, (summary, groups, added) in (("after", after), ("before", before)):
        out.write(
            f'<h2 id="{key}">{key.title()} filtering · {len(groups)} unnamed groups · {summary["unnamed_faces"]} faces</h2>'
        )
        for n, g in enumerate(groups, 1):
            out.write(
                f"<article><h3>Group {n} · {len(g)} distinct photos</h3><section>"
            )
            for fid in g:
                show(fid, fid in added)
            out.write('</section><a href="#top">Back to top ↑</a></article>')
    sample_size = parameters["sample_size"]
    out.write(
        f'<h2 id="known">Known faces excluded · {len(excluded_known)} of {len(known)}</h2><section>'
    )
    for fid in random.Random(42).sample(
        excluded_known, min(len(excluded_known), sample_size)
    ):
        show(fid)
    out.write("</section>")
    for category in CATEGORIES:
        members = sorted(fid for fid, r in records.items() if r["category"] == category)
        sample = random.Random(42).sample(members, min(len(members), sample_size))
        out.write(
            f'<h2 id="{category}">{category.title()} · {len(members)} faces · {len(known.intersection(members))} known</h2>'
        )
        out.write(f"<article><p>Sample of {len(sample)}</p><section>")
        for fid in sample:
            show(fid)
        out.write("</section><details><summary>All measurements</summary>")
        for fid in members:
            out.write(
                f"<p>Face {fid} · {'Known' if fid in known else 'Unnamed'} · {escape(_caption(records[fid]))}</p>"
            )
        out.write('</details><a href="#top">Back to top ↑</a></article>')
    out.write("</html>")


if __name__ == "__main__":
    compare_clustering.run_read_only(calibrate)
