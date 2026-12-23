"""Read-only handling of Synopticon's current annotation assessments."""

from collections import defaultdict

from synopticon.db.annotation_assessments import list_assessments
from synopticon.face_boxes import MATCH_IOU

from .native_review import _clip_bbox, _iou


def assess(conn, settings, spaces, meta):
    enabled = settings.detection.validate_annotations
    status = "enabled" if enabled else "disabled"
    plans = {space: {"status": status, "annotations": []} for space in spaces}
    excluded = set()
    if not enabled:
        return plans, excluded

    detections = defaultdict(list)
    for fid, info in meta.items():
        detections[info["space"], info["photo_id"]].append((fid, info["bbox_norm"]))
    stale = {
        (r["space"], r["photo_id"])
        for r in conn.execute("""
            SELECT DISTINCT s.space, s.photo_id FROM syno_faces s
            JOIN photos p ON p.space=s.space AND p.id=s.photo_id
            WHERE s.synced_at < p.synced_at
        """)
    }
    for row in list_assessments(conn, settings):
        space, photo = row["space"], row["photo_id"]
        key = space, photo
        if space not in plans:
            continue
        box = tuple(row[k] for k in ("x1", "y1", "x2", "y2"))
        valid = all(v is not None for v in box) and _clip_bbox(box) == box
        verdict = row["verdict"]
        if verdict == "usable" and valid and key not in stale:
            continue
        matched = [
            fid for fid, local in detections[key]
            if fid == row["face_id"] or not valid or (local and _iou(local, box) >= MATCH_IOU)
        ]
        excluded.update(matched)
        candidate = (
            verdict == "high_confidence_non_face" and valid and key not in stale
            and bool(row["reason"]) and (row["person_id"] or 0) > 0
            and row["syno_face_id"] > 0
        )
        plans[space]["annotations"].append({
            "space": space, "photo_id": photo, "syno_face_id": row["syno_face_id"],
            "person_id": row["person_id"], "bbox": box if valid else None,
            "local_face_ids": matched, "verdict": verdict, "evidence": row["reason"],
            "action": "removal_candidate" if candidate else "ignore",
            "outcome": "blocked_unverified_removal" if candidate else "skipped",
        })
    return plans, excluded
