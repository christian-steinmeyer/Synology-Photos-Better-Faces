"""Native Synology Photos review and conservatively gated assignment.

No web GUI. Each identity is scoped to the DSM account's local SQLite database
and the explicit Synology personal/shared space. All NAS writes use public-to-
the-browser but undocumented Synology Photos HTTP APIs, never Synology's DB.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np

from synopticon import audit
from . import native_outliers, routing
from synopticon.db import store
from synopticon.syno import foto
from synopticon.syno.client import QuotedString, SynoClient

LOG = logging.getLogger("spbf.native")
ASSIGN_KINDS = frozenset({"assign", "low_confidence"})
REVIEW_KINDS = frozenset({"new_person", "assign", "low_confidence", "reassign"})
SWITCHES = {"outlier_review": "SPBF_OUTLIER_REVIEW_ENABLED",
            "write": "SPBF_WRITE_ENABLED", "native_review": "SPBF_NATIVE_REVIEW_ENABLED",
            "reassign_review": "SPBF_REASSIGN_REVIEW_ENABLED",
            "auto_assign": "SPBF_AUTO_ASSIGN_ENABLED", "calibrated": "SPBF_CALIBRATION_APPROVED"}
MODE_SWITCHES = {"outlier_review": ("write", "outlier_review"),
                 "reassign_review": ("write", "native_review", "reassign_review"),
                 "auto_assign": ("write", "auto_assign", "calibrated"),
                 "unnamed_group": ("write", "native_review")}


@dataclass(frozen=True)
class Policy:
    write: bool = False
    native_review: bool = False
    auto_assign: bool = False
    calibrated: bool = False
    assignment_floors: dict[str, float] = field(default_factory=dict)
    max_writes: int = 20
    max_faces_per_group: int = 200
    review_min_photos: int = 2
    reassign_review: bool = False
    outlier_review: bool = False
    outliers: native_outliers.Thresholds = native_outliers.Thresholds()

    @classmethod
    def from_env(cls, *, require_calibration: bool = True) -> "Policy":
        def flag(name: str) -> bool:
            value = os.getenv(name, "false").strip().lower()
            if value not in ("true", "false", "1", "0"):
                raise ValueError(f"{name} must be true or false")
            return value in ("true", "1")
        result = cls(
            outliers=native_outliers.Thresholds.from_env(),
            **{attr: flag(name) for attr, name in SWITCHES.items()},
            assignment_floors=routing.validate(json.loads(os.getenv("SPBF_ASSIGNMENT_FLOORS", "{}"))),
            max_writes=int(os.getenv("SPBF_MAX_WRITES", "20")),
            review_min_photos=int(os.getenv("SPBF_REVIEW_MIN_PHOTOS", "2")),
            max_faces_per_group=int(os.getenv("SPBF_MAX_GROUP_FACES", "200")),
        )
        if result.max_writes < 1 or result.max_faces_per_group < 1:
            raise ValueError("Write limits must be positive")
        if result.review_min_photos < 2:
            raise ValueError("SPBF_REVIEW_MIN_PHOTOS must be at least 2")
        if require_calibration and result.auto_assign and not result.calibrated:
            raise ValueError("Auto assignment requires explicit calibration approval")
        return result


def _iou(a: Iterable[float], b: Iterable[float]) -> float:
    x1, y1, x2, y2 = map(float, a)
    q1, r1, q2, r2 = map(float, b)
    intersection = max(0, min(x2, q2) - max(x1, q1)) * max(0, min(y2, r2) - max(y1, r1))
    union = (x2 - x1) * (y2 - y1) + (q2 - q1) * (r2 - r1) - intersection
    return intersection / union if union > 0 else 0.0


def _clip_bbox(value: Iterable[float]) -> tuple[float, float, float, float] | None:
    # Detectors keep boxes that cross the image edge; Synology's lie within 0..1.
    box = tuple(float(x) for x in value)
    if not all(math.isfinite(x) for x in box):
        return None
    x1, y1, x2, y2 = (min(1.0, max(0.0, x)) for x in box)
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def _matching_face(faces, bbox):
    matches = [f for f in faces if _iou(f.bbox.as_tuple(), bbox) >= 0.75]
    if len(matches) > 1:
        raise RuntimeError("Ambiguous overlapping Synology face annotations")
    return matches[0] if matches else None


def _journal(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS spbf_native_journal (
            review_id INTEGER NOT NULL,
            local_face_id INTEGER NOT NULL,
            space TEXT NOT NULL,
            photo_id INTEGER NOT NULL,
            syno_face_id INTEGER,
            person_id INTEGER,
            state TEXT NOT NULL,
            updated_at INTEGER NOT NULL,
            PRIMARY KEY (review_id, local_face_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS spbf_native_groups (
            review_id INTEGER NOT NULL,
            space TEXT NOT NULL,
            person_id INTEGER NOT NULL,
            PRIMARY KEY (review_id, space)
        )
    """)
    conn.execute("""CREATE INDEX IF NOT EXISTS spbf_native_face
        ON spbf_native_journal(space, local_face_id)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS spbf_review_members (
        space TEXT NOT NULL, face_id INTEGER NOT NULL, photo_id INTEGER NOT NULL,
        review_id INTEGER NOT NULL, run_id INTEGER, action TEXT NOT NULL,
        predicted INTEGER NOT NULL, retired INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (space, face_id), UNIQUE (space, review_id)
    )""")
    conn.execute("""CREATE INDEX IF NOT EXISTS spbf_review_pool
        ON spbf_review_members(space, action, predicted)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS spbf_native_retry (
        review_id INTEGER NOT NULL, space TEXT NOT NULL,
        failures INTEGER NOT NULL, retry_at INTEGER NOT NULL, error TEXT NOT NULL,
        PRIMARY KEY (review_id, space)
    )""")
    conn.commit()


def _log(conn, action: str, space: str, params: dict, result: dict | None, success: bool):
    audit.record(conn, action=f"spbf.{action}", api=f"{space}.Browse.Person", params=params,
                 response=result, success=success)


def _note(conn, review_id, local_face_id, space, photo_id, face_id, person_id, state):
    conn.execute("""
        INSERT INTO spbf_native_journal
        (review_id, local_face_id, space, photo_id, syno_face_id, person_id, state, updated_at)
        VALUES (?,?,?,?,?,?,?,?)
        ON CONFLICT(review_id,local_face_id) DO UPDATE SET
          syno_face_id=excluded.syno_face_id, person_id=excluded.person_id,
          state=excluded.state, updated_at=excluded.updated_at
    """, (review_id, local_face_id, space, photo_id, face_id, person_id, state, int(time.time())))
    conn.commit()


def _group_person(conn, review_id: int, space: str) -> int | None:
    row = conn.execute(
        "SELECT person_id FROM spbf_native_groups WHERE review_id=? AND space=?", (review_id, space)
    ).fetchone()
    return int(row["person_id"]) if row else None


def _save_group(conn, review_id: int, space: str, person_id: int):
    conn.execute(
        "INSERT INTO spbf_native_groups(review_id,space,person_id) VALUES (?,?,?) "
        "ON CONFLICT(review_id,space) DO UPDATE SET person_id=excluded.person_id",
        (review_id, space, person_id),
    )
    conn.commit()


# Review-only complete-link cutoff, independent of automatic assignment.
REVIEW_COSINE = 0.60


@dataclass(frozen=True)
class ReviewFace:
    review_id: int
    face_id: int
    photo_id: int
    run_id: int | None


def _evidence(conn, face: ReviewFace, space, predicted):
    mapping = conn.execute("""
        SELECT c.map_space, c.mapped_person_id FROM cluster_members m
        JOIN clusters c ON c.run_id=m.run_id AND c.cluster_id=m.cluster_id
        WHERE m.run_id=? AND m.face_id=?
    """, (face.run_id, face.face_id)).fetchone()
    if predicted is not None and mapping and mapping["mapped_person_id"] is not None and (
        mapping["map_space"], mapping["mapped_person_id"]
    ) != (space, predicted):
        return {}
    vectors = {}
    for row in conn.execute("""
        SELECT model, model_version, dim, vec FROM embeddings
        WHERE face_id=? AND variant='orig'
    """, (face.face_id,)):
        if len(row["vec"]) != 4 * row["dim"]:
            return {}
        vec = np.frombuffer(row["vec"], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm <= 0:
            return {}
        vectors[row["model"], row["model_version"], row["dim"]] = vec / norm
    return vectors


def _fits(conn, space, predicted, face, members):
    # Reject co-occurrence and weak links, including chains A~B~C where A!~C.
    if any(m.photo_id == face.photo_id for m in members):
        return False
    probe = _evidence(conn, face, space, predicted)
    if not probe:
        return False
    for member in members:
        other = _evidence(conn, member, space, predicted)
        if probe.keys() != other.keys() or any(
            probe[k] @ other[k] < REVIEW_COSINE for k in probe
        ):
            return False
    return True


def _unnamed(client, space, group_id):
    try:
        person = foto.get_person(client, space, group_id)
    except LookupError:
        return False
    return (person.id == group_id and getattr(person, "space", space) == space
            and not (person.name or "").strip())


class ReviewGroups:
    """One account DB and space. Only explicitly compatible actions share a pool."""

    def __init__(self, conn, space, limit):
        self.conn, self.space, self.limit = conn, space, limit
        self.planned = {}

    def choose(self, action, predicted, face, *, client=None, pinned=None):
        """Return a native ID or, in preview, a provisional seed review ID."""
        conn, space = self.conn, self.space
        candidates = {}
        for row in conn.execute("""
            SELECT m.*, g.person_id FROM spbf_review_members m
            JOIN spbf_native_groups g ON g.review_id=m.review_id AND g.space=m.space
            WHERE m.space=? AND m.action=? AND m.predicted=? AND m.retired=0
            ORDER BY m.review_id
        """, (space, action, predicted)):
            if pinned is not None and row["person_id"] != pinned:
                continue
            if row["review_id"] == face.review_id:
                continue
            candidates.setdefault(row["person_id"], []).append(
                ReviewFace(row["review_id"], row["face_id"], row["photo_id"], row["run_id"])
            )
        for (pool, identity, target), members in self.planned.items():
            if (pool, identity) == (action, predicted):
                candidates.setdefault(target, []).extend(members)
        for target, members in candidates.items():
            identity = None if action.startswith("outlier:") else predicted
            if len(members) >= self.limit or not _fits(conn, space, identity, face, members):
                continue
            if client is None or _unnamed(client, space, target):
                return target
            conn.execute("""
                UPDATE spbf_review_members SET retired=1 WHERE space=? AND review_id IN
                (SELECT review_id FROM spbf_native_groups WHERE space=? AND person_id=?)
            """, (space, space, target))
            conn.commit()
        return None

    def reserve(self, action, predicted, face, client):
        conn, space = self.conn, self.space
        prior = conn.execute("""
            SELECT * FROM spbf_review_members WHERE space=? AND face_id=?
        """, (space, face.face_id)).fetchone()
        if prior:
            if (prior["review_id"] != face.review_id or prior["retired"]
                    or prior["action"] != action or prior["predicted"] != predicted):
                raise RuntimeError("Face already reserved by another review")
            # A direct add may have succeeded before timeout. Never interpret
            # its destination as staging and separate a human's named face.
            target = _group_person(conn, face.review_id, space)
            if target and self.choose(action, predicted, face, client=client, pinned=target) is None:
                # A seed can have a saved ID but no peers after interrupted separate.
                seed = conn.execute("""
                    SELECT state FROM spbf_native_journal WHERE review_id=? AND local_face_id=?
                """, (face.review_id, face.face_id)).fetchone()
                if seed and seed["state"] == "separating" and _unnamed(client, space, target):
                    return target
                raise RuntimeError("Interrupted group write needs manual review")
            return target
        target = self.choose(action, predicted, face, client=client)
        return self.record(action, predicted, face, target)

    def record(self, action, predicted, face, target):
        conn, space = self.conn, self.space
        conn.execute("""
            INSERT INTO spbf_review_members
            (space, face_id, photo_id, review_id, run_id, action, predicted)
            VALUES (?,?,?,?,?,?,?)
        """, (space, face.face_id, face.photo_id, face.review_id, face.run_id, action, predicted))
        if target:
            _save_group(conn, face.review_id, space, target)
        conn.commit()
        return target


def _source_faces(conn, payload: dict, kind: str, run_id: int | None):
    """Return actual local detections and normalized bboxes, including a whole new cluster."""
    if kind == "new_person":
        ids = [int(x) for x in payload.get("face_ids", [])]
        if not ids:
            return []
        # Crossref stores exemplars, but the group may contain more faces. Use
        # the ORIGINAL proposal's run, and any surviving exemplar: re-extracting
        # a photo deletes its faces' memberships.
        marks = ",".join("?" * len(ids))
        cluster = (conn.execute(f"""
            SELECT cluster_id FROM cluster_members
            WHERE run_id=? AND face_id IN ({marks}) LIMIT 1
        """, (run_id, *ids)).fetchone() if run_id is not None and not payload.get("singleton") else None)
        if cluster:
            ids = [int(r["face_id"]) for r in conn.execute("""
                SELECT face_id FROM cluster_members WHERE run_id=? AND cluster_id=?
                ORDER BY face_id
            """, (run_id, cluster["cluster_id"]))]
    else:
        ids = [int(payload["face_id"])]
    result = []
    for face_id in ids:
        row = conn.execute("""
            SELECT f.face_id, f.space, f.photo_id, f.x, f.y, f.w, f.h,
                   p.width, p.height, p.deleted
            FROM faces f JOIN photos p ON p.space=f.space AND p.id=f.photo_id
            WHERE f.face_id=?
        """, (face_id,)).fetchone()
        if not row or row["deleted"] or not row["width"] or not row["height"]:
            continue
        width, height = float(row["width"]), float(row["height"])
        bbox = _clip_bbox((row["x"]/width, row["y"]/height,
                           (row["x"]+row["w"])/width, (row["y"]+row["h"])/height))
        if bbox is None:
            LOG.warning("Skipping face %s: its box lies outside photo %s",
                        row["face_id"], row["photo_id"])
            continue
        result.append((int(row["face_id"]), row["space"], int(row["photo_id"]), bbox))
    return result


def _staging_person(conn, client, space: str) -> int:
    # The staging ID can be any existing identity; only an added face is moved,
    # never its original contents. Prefer a dedicated service-created identity.
    key = f"SPBF_STAGING_PERSON_{space.upper()}"
    configured = int(os.getenv(key, os.getenv("SPBF_STAGING_PERSON_ID", "0")))
    if configured <= 0:
        # Reuse an existing unnamed People group as temporary staging.
        # We never alter its original faces, only the newly inserted face.
        candidate = next((p for p in foto.list_persons(client, space, show_more=True)
                          if not (p.name or "").strip() and (p.item_count or 0) > 0), None)
        if candidate is None:
            raise ValueError(
                f"No unnamed staging person in {space}; set {key} to an existing person ID"
            )
        configured = candidate.id
    person = foto.get_person(client, space, configured)
    if person.id != configured:
        raise RuntimeError("Staging person lookup mismatch")
    return configured


def _add_face(conn, client, space, photo_id, bbox, person_id, review_id, face_id):
    """Create face and verify readback; recover ambiguous API responses by reread."""
    existing = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
    if existing:
        raise RuntimeError("Face appeared during write preparation, retry with fresh annotations")
    x1, y1, x2, y2 = bbox
    api = client.api_name(space, "Browse.Person")
    params = {"id_item": photo_id, "face": [{
        "face_id_temp": f"{photo_id}-0",
        "person_id": person_id,
        "face_bounding_box": {
            "top_left": {"x": x1, "y": y1},
            "bottom_right": {"x": x2, "y": y2},
        },
    }]}
    # Journal intent BEFORE network call: a timeout may have succeeded server-side.
    _note(conn, review_id, face_id, space, photo_id, None, person_id, "intent")
    try:
        response = client.call(api, "add_face", version=client.version_for(api, 3), **params)
    except Exception:
        _log(conn, "add_face.error", space, {"photo_id": photo_id, "review_id": review_id}, None, False)
        raise
    _log(conn, "add_face", space, {"photo_id": photo_id, "person_id": person_id,
                                  "review_id": review_id}, response, True)
    found = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
    if not found or found.person_id != person_id:
        raise RuntimeError(f"add_face did not verify for photo {photo_id}")
    _note(conn, review_id, face_id, space, photo_id, found.face_id, person_id, "added")
    return found


def _separate_unnamed(conn, client, space, photo_id, bbox, review_id, local_id, current, *, target=None, excluded=None):
    api = client.api_name(space, "Browse.Person")
    source_person = current.person_id
    # Write intent before the non-atomic API operation, then reconcile from readback.
    _note(conn, review_id, local_id, space, photo_id, current.face_id, current.person_id,
          "separating")
    try:
        response = client.call(api, "separate", version=client.version_for(api, 1),
                               face_id=[current.face_id], name=QuotedString(""),
                               **({"target_id": target} if target else {}))
    except Exception:
        _log(conn, "separate_unnamed.error", space, {"face_id": current.face_id,
                                                   "review_id": review_id}, None, False)
        raise
    _log(conn, "separate_unnamed", space, {"face_id": current.face_id,
                                          "review_id": review_id}, response, True)
    found = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
    if (not found or found.face_id != current.face_id or found.person_id is None
            or found.person_id == source_person or found.name
            or (target and found.person_id != target)
            or (excluded is not None and (found.person_id == excluded
                                          or not _unnamed(client, space, found.person_id)))):
        raise RuntimeError("New unnamed person not verified after separate")
    # Commit the group ID first. A crash here must never mark its first
    # face complete while leaving the group ID unavailable for later faces.
    _save_group(conn, review_id, space, found.person_id)
    _note(conn, review_id, local_id, space, photo_id, found.face_id, found.person_id, "complete")
    return found.person_id


def _apply_unknown_face(conn, client, review_id, local_id, space, photo_id, bbox,
                        group_person: int | None, staging_id: int | None, *, recovery=False) -> int:
    current = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
    if recovery:
        if not current:
            raise RuntimeError("Interrupted face is missing")
        saved = conn.execute("""
            SELECT syno_face_id FROM spbf_native_journal WHERE review_id=? AND local_face_id=?
        """, (review_id, local_id)).fetchone()
        if saved["syno_face_id"] not in (None, current.face_id):
            raise RuntimeError("Interrupted face ID changed")
        if group_person and (current.person_id != group_person or current.name):
            raise RuntimeError("Interrupted face moved to another person")
    if current:
        if group_person and current.person_id == group_person:
            _note(conn, review_id, local_id, space, photo_id, current.face_id, group_person, "complete")
            return group_person
        # Only a face *we* staged may be moved, and only the journal knows which
        # person it was staged on: the staging person may have changed since.
        # An "intent" row has no face id yet, as add_face may have succeeded
        # before the client recorded its response.
        prior = conn.execute("""
            SELECT syno_face_id, person_id, state FROM spbf_native_journal
            WHERE review_id=? AND local_face_id=?
        """, (review_id, local_id)).fetchone()
        ours = bool(prior and prior["state"] in ("intent", "added", "separating")
                    and prior["person_id"] is not None
                    and prior["syno_face_id"] in (None, current.face_id))
        staged = ours and current.person_id == prior["person_id"]
        # Interrupted between separate() and recording the new person.
        if (ours and not staged and not group_person and prior["state"] == "separating"
                and current.person_id is not None and current.name == ""):
            _save_group(conn, review_id, space, int(current.person_id))
            _note(conn, review_id, local_id, space, photo_id, current.face_id, current.person_id, "complete")
            return int(current.person_id)
        if not staged:
            raise RuntimeError(f"Existing non-staged face on photo {photo_id}; manual review required")
        if not group_person:
            return _separate_unnamed(conn, client, space, photo_id, bbox, review_id, local_id, current)
        # Moving to the established group, never creating another one.
        api = client.api_name(space, "Browse.Person")
        try:
            response = client.call(api, "separate", version=client.version_for(api, 1),
                                   face_id=[current.face_id], target_id=group_person,
                                   name=QuotedString(""))
        except Exception:
            _log(conn, "move_to_group.error", space, {"face_id": current.face_id,
                                                     "target_id": group_person}, None, False)
            raise
        _log(conn, "move_to_group", space, {"face_id": current.face_id,
                                           "target_id": group_person}, response, True)
        readback = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
        if not readback or readback.person_id != group_person:
            raise RuntimeError("Move to unnamed group did not verify")
        _note(conn, review_id, local_id, space, photo_id, readback.face_id, group_person, "complete")
        return group_person

    # After the first face establishes a new unnamed person, add all remaining
    # faces directly to that identity. Only the first face needs staging.
    target = group_person or staging_id
    current = _add_face(conn, client, space, photo_id, bbox, target, review_id, local_id)
    if group_person:
        if current.person_id != group_person:
            raise RuntimeError("Expected existing unknown group, got another assignment")
        _note(conn, review_id, local_id, space, photo_id, current.face_id, group_person, "complete")
        return group_person
    return _separate_unnamed(conn, client, space, photo_id, bbox, review_id, local_id, current)


def _direct_assign(conn, client, review_id, local_id, space, photo_id, bbox, person_id) -> None:
    current = _matching_face(foto.list_item_faces(client, space, photo_id), bbox)
    if current:
        if current.person_id != person_id:
            raise RuntimeError("Synology already annotated this face with another identity")
        _note(conn, review_id, local_id, space, photo_id, current.face_id, person_id, "complete")
        return
    result = _add_face(conn, client, space, photo_id, bbox, person_id, review_id, local_id)
    if result.person_id != person_id:
        raise RuntimeError("Assigned person did not verify")
    _note(conn, review_id, local_id, space, photo_id, result.face_id, person_id, "complete")


def _decision(row, policy):
    if row["kind"] not in ASSIGN_KINDS:
        return {"auto_assign_eligible": False, "reason": row["kind"]}
    try:
        payload = json.loads(row["payload_json"])
    except (TypeError, ValueError):
        payload = None
    if not isinstance(payload, dict):
        return {"auto_assign_eligible": False, "reason": "invalid_payload"}
    return routing.prediction(payload, row["confidence"], policy.assignment_floors)


def _mode(row, policy: Policy) -> str | None:
    if row["kind"] == "reassign":
        return "reassign_review" if policy.native_review and policy.reassign_review else None
    if policy.auto_assign and policy.calibrated and _decision(row, policy)["auto_assign_eligible"]:
        return "auto_assign"
    return "unnamed_group" if policy.native_review else None


def _predicted_person(payload: dict) -> int:
    person_id = int(payload["person_id"])
    if person_id <= 0:
        raise ValueError("Invalid predicted person_id")
    return person_id


def _set_status(conn, row_id: int, status: str) -> None:
    conn.execute(
        "UPDATE review_queue SET status=?, decided_at=? WHERE item_id=?",
        (status, int(time.time()), row_id),
    )
    conn.commit()


def _pending_faces(conn, review_id, faces):
    completed = {
        (row["space"], row["local_face_id"])
        for row in conn.execute(
            "SELECT space, local_face_id FROM spbf_native_journal "
            "WHERE review_id=? AND state='complete'", (review_id,)
        )
    }
    return [face for face in faces if (face[1], face[0]) not in completed]


def _record_failure(conn, review_id, space, exc):
    prior = conn.execute(
        "SELECT failures FROM spbf_native_retry WHERE review_id=? AND space=?",
        (review_id, space),
    ).fetchone()
    failures = (int(prior["failures"]) if prior else 0) + 1
    # Retry with exponential backoff, capped at one week. Keep the original
    # pending proposal and any incomplete write journal for reconciliation.
    delay = min(7 * 86400, 3600 * 2 ** min(failures - 1, 8))
    conn.execute("""
        INSERT INTO spbf_native_retry(review_id, space, failures, retry_at, error)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(review_id, space) DO UPDATE SET failures=excluded.failures,
        retry_at=excluded.retry_at, error=excluded.error
    """, (review_id, space, failures, int(time.time()) + delay, str(exc)[:1000]))
    conn.commit()


def _clear_failure(conn, review_id, space):
    conn.execute("DELETE FROM spbf_native_retry WHERE review_id=? AND space=?",
                 (review_id, space))
    conn.commit()


def _backing_off(conn, review_id: int, space: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM spbf_native_retry WHERE review_id=? AND space=? AND retry_at>?",
        (review_id, space, int(time.time())),
    ).fetchone() is not None


def _queued(conn, space: str, run_id=None):
    rows = conn.execute("""
        SELECT q.* FROM review_queue q
        LEFT JOIN spbf_native_retry r ON r.review_id=q.item_id AND r.space=?
        WHERE q.status='pending' AND (CAST(? AS INTEGER) IS NULL OR q.run_id=?)
              AND q.kind IN ('assign','low_confidence','new_person','reassign')
        ORDER BY CASE WHEN r.failures IS NULL THEN 0 ELSE 1 END,
                 COALESCE(r.retry_at, 0),
                 CASE q.kind WHEN 'new_person' THEN 0 ELSE 1 END, q.item_id
    """, (space, run_id, run_id)).fetchall()
    # Multiple runs can leave competing predictions for the same native face.
    # Do not let queue order break a tie or spend the preview budget twice.
    claims = {}
    for row in rows:
        if row["kind"] != "reassign":
            continue
        try:
            p = json.loads(row["payload_json"])
            if p["space"] != space:
                continue
            key = (p["photo_id"], p["syno_face_id"])
            claim = (p["face_id"], p["from_person_id"], p["person_id"])
            if key not in claims:
                claims[key] = (claim, row)
            elif claims[key][0] != claim:
                claims[key] = (None, None)
        except (ValueError, KeyError, TypeError):
            continue
    ids = {r["item_id"] for _, r in claims.values() if r is not None}
    return [r for r in rows if r["kind"] != "reassign" or r["item_id"] in ids]


def _credible_disagreement(conn, row, payload, face, space):
    """Fail closed on missing source evidence, ambiguous predictions or prior writes."""
    predicted = payload.get("person_id")
    source = payload.get("from_person_id")
    native = payload.get("syno_face_id")
    score, baseline = row["confidence"], payload.get("from_similarity")
    margin = payload["nearest_person"].get("margin") if "nearest_person" in payload else 1.0
    box = payload.get("bbox_normalized")
    if (not all(type(v) is int and v > 0 for v in (predicted, source, native))
            or source == predicted or not (payload.get("from_person_name") or "").strip()
            or payload.get("photo_id") != face.photo_id
            or not box or len(box) != 4 or not _clip_bbox(box)
            or score is None or not 0.60 <= score <= 1
            or baseline is None or not -1 <= baseline <= score - 0.10
            or margin is None or not 0.10 <= margin <= 2):
        return False
    if conn.execute("""
        SELECT 1 FROM spbf_native_journal WHERE space=? AND
            (local_face_id=? OR (photo_id=? AND syno_face_id=?))
        UNION ALL SELECT 1 FROM spbf_review_members WHERE space=? AND face_id=?
    """, (space, face.face_id, face.photo_id, native, space, face.face_id)).fetchone():
        return False
    detection = conn.execute("SELECT det_score FROM faces WHERE face_id=?", (face.face_id,)).fetchone()
    return (0.90 <= (detection["det_score"] or 0) <= 1
            and bool(_evidence(conn, face, space, predicted)))


def _live_source(client, space, photo_id, bbox, payload):
    annotations = foto.list_item_faces(client, space, photo_id)
    matches = [f for f in annotations if _iou(f.bbox.as_tuple(), bbox) >= 0.75]
    if len(matches) != 1 or (payload.get("person_id") and any(
            f.person_id == payload["person_id"] for f in annotations)):
        return None
    current = matches[0]
    if (current.face_id == payload["syno_face_id"]
            and current.person_id == payload["from_person_id"]
            and current.name == payload["from_person_name"]
            and _iou(current.bbox.as_tuple(), payload["bbox_normalized"]) >= 0.75):
        return current
    return None


def _proposal_faces(conn, row, space: str):
    """Payload, surviving faces and those in space; None for another space's proposal."""
    payload = json.loads(row["payload_json"])
    if row["kind"] != "new_person" and payload.get("space") != space:
        return None
    all_faces = _source_faces(conn, payload, row["kind"], row["run_id"])
    faces = [f for f in all_faces if f[1] == space]
    if row["kind"] == "reassign" and faces and _pending_faces(conn, row["item_id"], faces):
        local_id, _, photo_id, _ = faces[0]
        face = ReviewFace(row["item_id"], local_id, photo_id, row["run_id"])
        if not _credible_disagreement(conn, row, payload, face, space):
            return None
    return payload, all_faces, faces


def _outlier_pools(conn, space, run):
    """Follow surviving members across reclustering, never a recycled cluster ID."""
    pools = defaultdict(set)
    clusters = defaultdict(set)
    # Staged faces are absent from the new reference graph. Their original
    # cluster peers can establish continuity without restoring the staged vote.
    for row in conn.execute("""
        SELECT DISTINCT c.cluster_id, m.action, m.predicted
        FROM spbf_review_members m
        JOIN cluster_members seed ON seed.run_id=m.run_id AND seed.face_id=m.face_id
        JOIN cluster_members peer ON peer.run_id=seed.run_id AND peer.cluster_id=seed.cluster_id
        JOIN cluster_members c ON c.face_id=peer.face_id AND c.run_id=?
        JOIN faces f ON f.face_id=c.face_id AND f.space=m.space
        WHERE m.space=? AND m.action LIKE 'outlier:%'
    """, (run, space)):
        pool = (row["action"], row["predicted"])
        pools[row["cluster_id"]].add(pool)
        clusters[pool].add(row["cluster_id"])
    # A split or merge leaves no unique group to extend.
    result = {}
    for cid, keys in pools.items():
        key = next(iter(keys))
        result[cid] = key if len(keys) == 1 and len(clusters[key]) == 1 else None
    return result


def _route_outliers(conn, space, policy, candidates, used, *, client=None, stats=None):
    """Use the same group selection in local preview and live execution."""
    groups = ReviewGroups(conn, space, policy.max_faces_per_group)
    entries = []
    completed = set()
    if not candidates:
        return entries
    pools = _outlier_pools(conn, space, candidates[0].run)
    for item in candidates:
        # Queue IDs are positive. Negative local face IDs give the existing
        # journal a stable key without inserting synthetic upstream proposals.
        rid = -item.fid
        pool = pools.get(item.cluster, (f"outlier:{item.run}", item.cluster))
        if pool is None:
            continue
        action, cluster_key = pool
        source = item.source
        faces = _source_faces(conn, {"face_id": item.fid}, "outlier", item.run)
        if not faces or faces[0][1] != space:
            continue
        fid, _, photo, bbox = faces[0]
        if conn.execute("""
            SELECT 1 FROM spbf_native_journal WHERE space=? AND
                (local_face_id=? OR (photo_id=? AND syno_face_id=?))
            UNION ALL SELECT 1 FROM spbf_review_members WHERE space=? AND face_id=?
        """, (space, fid, photo, item.native, space, fid)).fetchone():
            continue
        face = ReviewFace(rid, fid, photo, item.run)
        if client is not None and used >= policy.max_writes:
            break
        try:
            target = groups.choose(action, cluster_key, face, client=client)
            # Never split a full, incompatible, retired or interrupted cluster.
            existing = conn.execute("""
                SELECT 1 FROM spbf_review_members WHERE space=? AND action=? AND predicted=?
            """, (space, action, cluster_key)).fetchone()
            planned = any(k[:2] == pool for k in groups.planned)
            if target is None and (existing or planned):
                outcome = "group_limit_or_conflict"
            elif used >= policy.max_writes:
                outcome = "write_budget"
            else:
                outcome = "write"
            if client is None:
                destination = ({"group_id": target} if target and target > 0 else
                               {"new_group": True, "seed_review_id": target or rid})
                entries.append(dict(review_id=rid, kind="outlier", mode="outlier_review",
                                    space=space, photo_id=photo, local_face_id=fid,
                                    cluster_id=item.cluster, similarity=item.similarity,
                                    auto_assign_eligible=False, confidence=None,
                                    source=dict(person_id=source, face_id=item.native),
                                    target=destination if outcome != "group_limit_or_conflict" else None,
                                    outcome=outcome))
                if outcome == "write":
                    groups.planned.setdefault((action, cluster_key, target or rid), []).append(face)
                    used += 1
                continue
            if outcome != "write":
                stats["skipped"] += 1
                continue
            try:
                person = foto.get_person(client, space, source)
            except LookupError:
                stats["skipped"] += 1
                continue
            current = _live_source(client, space, photo, bbox, {
                "syno_face_id": item.native, "from_person_id": source,
                "from_person_name": item.name, "bbox_normalized": bbox, "person_id": target,
            })
            if (person.id != source or person.space != space or person.name != item.name
                    or (person.item_count or 0) <= policy.outliers.retain or current is None):
                stats["skipped"] += 1
                continue
            groups.record(action, cluster_key, face, target)
            stats["face_writes"] += 1
            used += 1
            group = _separate_unnamed(conn, client, space, photo, bbox, rid, fid,
                                      current, target=target, excluded=source)
            if group not in completed:
                completed.add(group)
                stats["unknown_groups"] += 1
        except Exception:
            if client is None:
                raise
            LOG.exception("Outlier review failed for face %s in %s", fid, space)
            stats["failed"] += 1
            if stats["failed"] >= 3:
                break
    return entries


def process(conn, client, space: str, policy: Policy, settings=None, *, run_id=None,
            candidates=None) -> dict:
    """Process pending proposals independently by space; defer failing rows."""
    _journal(conn)
    rows = _queued(conn, space, run_id)
    stats = {"proposals": len(rows), "assigned": 0, "unknown_groups": 0,
             "skipped": 0, "failed": 0, "deferred": 0, "face_writes": 0}
    if not (policy.native_review or policy.auto_assign or policy.outlier_review):
        return stats
    groups = ReviewGroups(conn, space, policy.max_faces_per_group)
    staging_id = None
    completed_groups = set()
    for row in rows:
        row_id = int(row["item_id"])
        mode = _mode(row, policy)
        if mode is None:
            stats["skipped"] += 1
            continue
        automatic = mode == "auto_assign"
        try:
            found = _proposal_faces(conn, row, space)
            if found is None:
                continue
            payload, all_faces, faces = found
            if not faces:
                stats["skipped"] += 1
                continue
            pending = _pending_faces(conn, row_id, faces)
            if not policy.write:
                LOG.info("DRY RUN space=%s item=%s mode=%s faces=%s confidence=%s",
                         space, row_id, "assign" if automatic else "unknown", len(pending), row["confidence"])
                stats["skipped"] += 1
                continue
            if pending and _backing_off(conn, row_id, space):
                stats["deferred"] += 1
                continue
            person_id = _predicted_person(payload) if automatic else None
            group_id = _group_person(conn, row_id, space)
            for face_id, face_space, photo_id, bbox in pending[:policy.max_faces_per_group]:
                if stats["face_writes"] >= policy.max_writes:
                    return stats
                if mode == "reassign_review":
                    current = _live_source(client, space, photo_id, bbox, payload)
                    if current is None:
                        stats["skipped"] += 1
                        continue
                    face = ReviewFace(row_id, face_id, photo_id, row["run_id"])
                    predicted = payload["person_id"]
                    group_id = groups.reserve("reassign", predicted, face, client)
                    if group_id in (predicted, current.person_id):
                        raise RuntimeError("Review destination conflicts with identity evidence")
                    stats["face_writes"] += 1
                    group_id = _separate_unnamed(
                        conn, client, space, photo_id, bbox, row_id, face_id, current,
                        target=group_id, excluded=predicted,
                    )
                    continue
                if run_id is not None:
                    # Changes since sync must never turn an existing annotation into a new one.
                    live = foto.list_item_faces(client, space, photo_id)
                    if any(_iou(f.bbox.as_tuple(), bbox) >= .3 or
                           (automatic and f.person_id == person_id) for f in live):
                        stats["skipped"] += 1
                        continue
                    if automatic:
                        try:
                            target = foto.get_person(client, space, person_id)
                        except LookupError:
                            stats["skipped"] += 1
                            continue
                        if (target.id != person_id or target.space != space or
                                not target.name or target.name != payload.get("person_name")):
                            stats["skipped"] += 1
                            continue
                # Count attempts, including failed/ambiguous writes, against the budget.
                stats["face_writes"] += 1
                if automatic:
                    _direct_assign(conn, client, row_id, face_id, face_space, photo_id, bbox, person_id)
                else:
                    if conn.execute("""
                        SELECT 1 FROM spbf_native_journal
                        WHERE space=? AND local_face_id=? AND review_id<>?
                        UNION ALL SELECT 1 FROM spbf_review_members
                        WHERE space=? AND face_id=? AND review_id<>?
                    """, (space, face_id, row_id, space, face_id, row_id)).fetchone():
                        raise RuntimeError("Face already journaled by another review")
                    if row["kind"] in ASSIGN_KINDS and payload.get("person_id"):
                        face = ReviewFace(row_id, face_id, photo_id, row["run_id"])
                        group_id = groups.reserve("assignment", _predicted_person(payload), face, client)
                    elif group_id and not _unnamed(client, space, group_id):
                        if payload.get("continuation"):
                            stats["skipped"] += 1
                            break
                        if conn.execute("""
                            SELECT 1 FROM spbf_native_journal WHERE review_id=? AND local_face_id=?
                        """, (row_id, face_id)).fetchone():
                            raise RuntimeError("Interrupted group write needs manual review")
                        group_id = None
                    if group_id is None and staging_id is None:
                        staging_id = _staging_person(conn, client, space)
                    group_id = _apply_unknown_face(conn, client, row_id, face_id,
                                                   face_space, photo_id, bbox, group_id, staging_id)
            _clear_failure(conn, row_id, space)
            # Completion is global only after every surviving face in every
            # represented space has a completed journal record.
            if not _pending_faces(conn, row_id, all_faces):
                _set_status(conn, row_id, "applied")
                if automatic:
                    stats["assigned"] += 1
                else:
                    completed_groups.add(group_id)
                    stats["unknown_groups"] = len(completed_groups)
        except Exception as exc:
            stats["failed"] += 1
            LOG.exception("Could not apply proposal review_id=%s space=%s", row_id, space)
            if policy.write:
                _record_failure(conn, row_id, space, exc)
            # A bounded circuit breaker remains useful for NAS-wide outages,
            # but deferred rows no longer monopolize subsequent invocations.
            if stats["failed"] >= 3:
                break
    if (policy.write and policy.outlier_review and stats["failed"] < 3
            and stats["face_writes"] < policy.max_writes):
        if candidates is None:
            candidates = native_outliers.discover(conn, settings, space, policy.outliers)
        _route_outliers(conn, space, policy, candidates, stats["face_writes"], client=client, stats=stats)
    return stats


def _plan(conn, space: str, policy: Policy, run_id=None) -> dict[int, list[dict]]:
    """Each proposal's faces as `process` would treat them under policy with writes on,
    if no write failed."""
    plan: dict[int, list[dict]] = {}
    groups = ReviewGroups(conn, space, policy.max_faces_per_group)
    writes = 0
    for row in _queued(conn, space, run_id):
        mode = _mode(row, policy)
        if mode is None:
            continue
        row_id = int(row["item_id"])
        entry = {"review_id": row_id, "kind": row["kind"], "space": space, "mode": mode,
                 "confidence": row["confidence"],
                 **_decision(row, policy),
                 "photo_id": None, "local_face_id": None, "target": None}
        try:
            found = _proposal_faces(conn, row, space)
            if found is None:
                continue
            payload, all_faces, faces = found
            if not faces:
                if not all_faces:
                    plan[row_id] = [{**entry, "outcome": "no_surviving_face"}]
                continue
            if entry["auto_assign_eligible"] and mode != "auto_assign":
                entry["reason"] = "automatic_assignment_disabled"
            if mode == "reassign_review":
                entry["source"] = {"person_id": payload["from_person_id"],
                                   "face_id": payload["syno_face_id"]}
            if mode == "auto_assign":
                target = {"person_id": _predicted_person(payload)}
            else:
                group_id = _group_person(conn, row_id, space)
                target = {"group_id": group_id} if group_id else {"new_group": True}
            backoff = _backing_off(conn, row_id, space)
            entries = []
            for i, (face_id, _, photo_id, _) in enumerate(_pending_faces(conn, row_id, faces)):
                if backoff:
                    outcome = "retry_backoff"
                elif i >= policy.max_faces_per_group:
                    outcome = "group_limit"
                elif writes >= policy.max_writes:
                    outcome = "write_budget"
                else:
                    writes += 1
                    outcome = "write"
                if (mode != "auto_assign" and row["kind"] != "new_person"
                        and payload.get("person_id") and not group_id):
                    face = ReviewFace(row_id, face_id, photo_id, row["run_id"])
                    predicted = _predicted_person(payload)
                    action = "reassign" if mode == "reassign_review" else "assignment"
                    candidate = groups.choose(action, predicted, face)
                    if candidate:
                        target = ({"group_id": candidate} if candidate > 0 else
                                  {"new_group": True, "seed_review_id": -candidate})
                    if outcome == "write":
                        key = (action, predicted, candidate or -row_id)
                        groups.planned.setdefault(key, []).append(face)
                entries.append({**entry, "photo_id": photo_id, "local_face_id": face_id,
                                "target": target, "outcome": outcome})
            plan[row_id] = entries
        except Exception as exc:
            plan[row_id] = [{**entry, "outcome": "error", "error": str(exc)}]
    return plan


def _summary(faces: list[dict]) -> dict:
    modes: dict[str, dict] = {}
    groups: dict[tuple, dict] = {}
    for entry in faces:
        mode = modes.setdefault(entry["mode"], {"blocked_by": entry["blocked_by"],
                                                "outcomes": Counter()})
        mode["outcomes"][entry["outcome"]] += 1
        if entry["mode"] != "auto_assign" and entry["target"]:
            target = entry["target"]
            key = (("existing", target["group_id"]) if "group_id" in target else
                   ("new", target.get("seed_review_id", entry["review_id"])))
            group = groups.setdefault(key, {
                "review_id": entry["review_id"], "target": entry["target"], "outcomes": Counter()})
            group["outcomes"][entry["outcome"]] += 1
    return {"modes": modes, "groups": list(groups.values())}


def preview(conn, space: str, policy: Policy, settings=None, *, run_id=None,
            candidates=None) -> dict:
    """Every face a run in space would write, from the local database alone.

    A face the switches already allow gets the outcome a run would give it with
    writes on; any other face, the outcome with every switch on.
    """
    if run_id is None:
        _journal(conn)
    allowed = _plan(conn, space, policy, run_id)
    everything = _plan(conn, space, replace(policy, native_review=True, reassign_review=True,
                                            auto_assign=True, calibrated=True), run_id)
    if candidates is not None or settings is not None or policy.outlier_review:
        if candidates is None:
            candidates = native_outliers.discover(conn, settings, space, policy.outliers)
        plan = allowed if policy.outlier_review else everything
        used = sum(e["outcome"] == "write" for batch in plan.values() for e in batch)
        for entry in _route_outliers(conn, space, policy, candidates, used):
            everything[entry["review_id"]] = [entry]
    faces = [{**entry, "blocked_by": [SWITCHES[s] for s in MODE_SWITCHES[entry["mode"]]
                                      if not getattr(policy, s)]}
             for review_id, entries in everything.items()
             for entry in allowed.get(review_id, entries)]
    return {"space": space,
            "switches": {name: getattr(policy, attr) for attr, name in SWITCHES.items()},
            "assignment_floors": policy.assignment_floors, "max_writes": policy.max_writes,
            "max_group_faces": policy.max_faces_per_group,
            "review_min_photos": policy.review_min_photos,
            "summary": _summary(faces), "faces": faces}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _report(conn, data_dir) -> None:
    """Export unresolved conflicts and weak detections; never delete anything."""
    _journal(conn)
    output = []
    for row in conn.execute("""
        SELECT review_id, local_face_id, space, photo_id, state, updated_at
        FROM spbf_native_journal WHERE state != 'complete'
    """):
        output.append({"type": "incomplete_native_write",
                       "review_id": int(row["review_id"]),
                       "local_face_id": int(row["local_face_id"]),
                       "space": row["space"], "photo_id": int(row["photo_id"]),
                       "state": row["state"], "updated_at": row["updated_at"]})
    for row in conn.execute("""
        SELECT r.review_id, r.space, r.failures, r.retry_at, r.error
        FROM spbf_native_retry r JOIN review_queue q ON q.item_id = r.review_id
        WHERE q.status = 'pending'
    """):
        output.append({"type": "deferred_native_proposal", **dict(row)})
    for row in conn.execute("""
        SELECT item_id, kind, payload_json, confidence FROM review_queue
        WHERE status='pending' AND kind IN ('merge','merge_named')
        ORDER BY item_id
    """):
        output.append({"type": "identity_warning", "id": int(row["item_id"]),
                       "kind": row["kind"], "confidence": row["confidence"],
                       "details": json.loads(row["payload_json"])})
    for row in conn.execute("""
        SELECT face_id, space, photo_id, detector, det_score
        FROM faces WHERE det_score < 0.50
        ORDER BY det_score ASC LIMIT 1000
    """):
        output.append({"type": "possible_false_positive", "face_id": int(row["face_id"]),
                       "space": row["space"], "photo_id": int(row["photo_id"]),
                       "detector": row["detector"], "score": row["det_score"]})
    path = Path(data_dir) / "spbf-issues.json"
    _write_json(path, output)
    LOG.info("Wrote %d inspection candidates to %s", len(output), path)


def main(argv=None) -> int:
    import argparse
    from synopticon.config import load_settings
    parser = argparse.ArgumentParser(description="Native Synology Photos headless writer")
    parser.add_argument("command", choices=["run", "preview", "report", "calibrate-outliers", "calibrate-routing"])
    parser.add_argument("--space", choices=["personal", "shared"])
    parser.add_argument("--floors", type=float, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args(argv)
    if args.seeds and (args.command != "calibrate-routing" or min(args.seeds) < 0):
        parser.error("--seeds requires calibrate-routing and nonnegative integers")
    if args.floors and (args.command != "calibrate-routing" or any(not 0 <= f <= 1 for f in args.floors)):
        parser.error("--floors requires calibrate-routing and values in [0, 1]")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings()
    conn = store.connect(settings)
    try:
        if args.command == "report":
            _report(conn, settings.storage.data_dir)
            return 0
        if args.command == "calibrate-outliers":
            if args.space is None:
                parser.error("--space is required for calibration")
            rule = native_outliers.Thresholds.from_env()
            diagnostics = {}
            metrics = native_outliers.discover(conn, settings, args.space, rule, calibrate=True,
                                               diagnostics=diagnostics)
            print(json.dumps({"account": Path(settings.storage.data_dir).name, "space": args.space,
                              "thresholds": {**asdict(rule), "min_cohesion": settings.crossref.min_cohesion},
                              "metrics": metrics, "diagnostics": diagnostics}, sort_keys=True, allow_nan=False))
            return 0
        from spbf.native_pipeline import invoke

        policy = Policy.from_env(require_calibration=args.command == "run")
        spaces = [args.space] if args.space else settings.nas.spaces
        if not set(spaces).issubset(settings.nas.spaces):
            parser.error("space is not configured for this account")
        if args.command == "calibrate-routing":
            from .native_pipeline import calibrate_routing
            _journal(conn)
            for space in spaces:
                for seed in dict.fromkeys(args.seeds or [42]):
                    metrics = calibrate_routing(conn, settings, space, policy, args.floors, seed=seed)
                    print(json.dumps({"account": Path(settings.storage.data_dir).name,
                                      "space": space, "seed": seed, "metrics": metrics},
                                     sort_keys=True), flush=True)
            return 0
        if args.command == "run" and policy.write and (
                policy.native_review or policy.auto_assign or policy.outlier_review):
            with SynoClient(settings, conn) as client:
                return invoke(conn, settings, spaces, policy, client)
        return invoke(conn, settings, spaces, policy, persist=args.command == "run")
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
