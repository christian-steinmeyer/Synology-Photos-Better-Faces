"""Simulate new-face routing from a local Better Faces queue. Never used by the writer."""

from collections import Counter, defaultdict
from contextlib import closing
import logging
import math
from pathlib import Path
import sqlite3

from . import native_review as native

LOG = logging.getLogger("spbf.routing")


def _finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _route(conn, entry, bbox, detector_floor):
    space, photo = entry["space"], entry["photo_id"]
    boxes = conn.execute("""
        SELECT x1,y1,x2,y2 FROM syno_faces WHERE space=? AND photo_id=?
    """, (space, photo))
    # Use the same conservative overlap boundary as cross-reference label matching.
    if any(native._iou(bbox, tuple(box)) >= 0.30 for box in boxes):
        return "skip", "existing_annotation"
    score = entry["det_score"]
    if not entry["detector"] or score is None or not 0 <= score <= 1:
        return "skip", "missing_or_invalid_detection"
    if score < detector_floor:
        return "skip", "weak_detection"
    if entry["kind"] == "new_person":
        return "review", "no_identity"
    pid = entry["person_id"]
    if type(pid) is not int or pid <= 0 or not conn.execute(
        "SELECT 1 FROM persons WHERE space=? AND id=? AND deleted=0", (space, pid)
    ).fetchone():
        return "skip", "unresolved_person"
    if conn.execute(
        "SELECT 1 FROM person_photos WHERE space=? AND person_id=? AND photo_id=?",
        (space, pid, photo),
    ).fetchone():
        return "skip", "person_already_tagged"
    similarity = entry["similarity"]
    if similarity is None or not -1 <= similarity <= 1:
        return "review", "invalid_similarity"
    if entry["floor"] is None:
        return "review", "unvalidated_source"
    if similarity < entry["floor"]:
        return "review", "below_source_floor"
    return "assign", "meets_simulated_floor"


def _entries(conn, space, floors, detector_floor):
    journal = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='spbf_native_journal'"
    ).fetchone()
    rows = conn.execute("""
        SELECT item_id,kind,payload_json,confidence,run_id FROM review_queue
        WHERE status='pending' AND kind IN ('assign','low_confidence','new_person')
        ORDER BY item_id
    """)
    for row in rows:
        base = dict(review_id=row["item_id"], run_id=row["run_id"], kind=row["kind"],
                    space=space, similarity=_finite(row["confidence"]))
        try:
            proposal = native._proposal_faces(conn, row, space)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            yield dict(base, action="skip", reason="invalid_proposal")
            continue
        if proposal is None:
            continue
        payload, all_faces, faces = proposal
        if not all_faces or (not faces and row["kind"] in native.ASSIGN_KINDS):
            yield dict(base, action="skip", reason="unresolved_face")
            continue
        source = None
        if row["kind"] in native.ASSIGN_KINDS:
            source = "nearest" if "nearest_person" in payload else "cluster"
        for fid, _, photo, bbox in faces:
            detector, score = conn.execute(
                "SELECT detector,det_score FROM faces WHERE face_id=?", (fid,)
            ).fetchone()
            entry = dict(base, face_id=fid, photo_id=photo, detector=detector,
                         det_score=_finite(score), source=source, floor=floors.get(source),
                         person_id=payload.get("person_id") if source else None)
            if journal and conn.execute(
                "SELECT 1 FROM spbf_native_journal WHERE space=? AND local_face_id=?",
                (space, fid),
            ).fetchone():
                entry.update(action="skip", reason="prior_write_attempt")
            elif source and payload.get("photo_id", photo) != photo:
                entry.update(action="skip", reason="photo_mismatch")
            else:
                entry["action"], entry["reason"] = _route(conn, entry, bbox, detector_floor)
            yield entry


def _group(conn, entries, limit):
    # A queue can contain several runs. Never simulate two writes for one face
    # or two assignments of one person in the same photo.
    occurrences = Counter(e.get("face_id") for e in entries)
    targets = Counter((e["photo_id"], e["person_id"]) for e in entries if e["action"] == "assign")
    pools = defaultdict(list)
    for e in entries:
        if e["action"] == "skip":
            continue
        if occurrences[e["face_id"]] > 1:
            e.update(action="skip", reason="duplicate_proposal")
            continue
        if e["action"] == "assign" and targets[e["photo_id"], e["person_id"]] > 1:
            e.update(action="review", reason="conflicting_assignments")
        if e["action"] != "review":
            continue
        face = native.ReviewFace(e["review_id"], e["face_id"], e["photo_id"], e["run_id"])
        pid = e["person_id"]
        key = ("identity", pid) if pid else ("cluster", face.review_id)
        for group in pools[key]:
            if len(group) < limit and (not pid or native._fits(conn, e["space"], pid, face, group)):
                group.append(face)
                break
        else:
            group = [face]
            pools[key].append(group)
        e["group_seed_face_id"] = group[0].face_id


def preview(home: Path, space: str, floors: dict, detector_floor: float, limit: int):
    uri = (home / "synopticon.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        entries = list(_entries(conn, space, floors, detector_floor))
        _group(conn, entries, limit)
    report = dict(simulation_only=True, account=home.name, space=space, floors=floors,
                  detector_floor=detector_floor, actions=Counter(e["action"] for e in entries),
                  reasons=Counter(e["reason"] for e in entries), faces=entries)
    path = home / f"spbf-routing-{space}.json"
    native._write_json(path, report)
    LOG.info("Wrote %s with simulated actions %s", path, dict(report["actions"]))
