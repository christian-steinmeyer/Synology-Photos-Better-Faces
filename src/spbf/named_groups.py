"""Read-only assessment of named groups nominated by the current clustering."""

import json
from collections import Counter, defaultdict

import numpy as np


def _dismissed(conn):
    pairs = set()
    for row in conn.execute("""
        SELECT payload_json FROM review_queue WHERE kind IN ('merge','merge_named')
        AND status IN ('hidden','approved','applied')
    """):
        try:
            payload = json.loads(row["payload_json"])
            a, b = payload["person_a"], payload["person_b"]
            pairs.add(frozenset((p["space"], int(p["person_id"])) for p in (a, b)))
        except (ValueError, KeyError, TypeError):
            return None
    return pairs


def _evaluate(pair, groups, members, photos, vectors, conflicts, busy, floor):
    a, b = pair
    entry = {"groups": [groups[a], groups[b]], "outcome": "abstain"}
    if conflicts.intersection(pair):
        return dict(entry, reason="conflicting_pairs")
    if busy.intersection(pair):
        return dict(entry, reason="identity_cleanup")
    if photos[a] & photos[b]:
        return dict(entry, reason="same_photo")

    matrices = []
    for key in pair:
        group = groups[key]
        rows = members[key]
        if (
            len(rows) != len(photos[key])
            or {photo for _, photo in rows} != photos[key]
            or len(rows) != len(vectors[key])
            or group["reported_photos"] != len(rows)
        ):
            return dict(entry, reason="incomplete_membership")
        if len(rows) < 3:
            return dict(entry, reason="insufficient_support")
        matrix = np.asarray(vectors[key], dtype=np.float64)
        # Each member must agree with the rest of its own group.
        support = (matrix @ matrix.sum(axis=0) - np.sum(matrix * matrix, axis=1)) / (
            len(rows) - 1
        )
        group["cohesion"] = float(support.mean())
        if not support.min() >= floor:
            return dict(entry, reason="mixed_membership")
        matrices.append(matrix)

    left, right = matrices
    weakest = min((left @ right.mean(axis=0)).min(), (right @ left.mean(axis=0)).min())
    entry["min_cross_similarity"] = float(weakest)
    if not weakest >= floor:
        return dict(entry, reason="weak_duplicate_evidence")

    source, target = sorted(entry["groups"], key=lambda g: g["photos"])
    if target["photos"] - source["photos"] < max(2, source["photos"] * 0.25):
        return dict(entry, reason="near_tie")
    if target["cohesion"] + 1e-6 < source["cohesion"]:
        return dict(entry, reason="conflicting_support")
    return dict(
        entry,
        source=source,
        target=target,
        reason="more_supported_photos",
        outcome="blocked_unverified_staging",
        effect="Staging would remove the source label before manual merge confirmation. "
        "The target would stay named.",
    )


def preview(conn, settings, validation, data, labels, native, disputed, spaces):
    result = {space: [] for space in spaces}
    if not validation.merges or "merge_named" not in settings.crossref.proposal_kinds:
        return result
    groups = {
        (r["space"], r["id"]): {
            "person_id": r["id"],
            "name": r["name"],
            "reported_photos": r["item_count"],
        }
        for r in conn.execute("""
            SELECT space,id,name,item_count FROM persons
            WHERE deleted=0 AND COALESCE(show,1)<>0 AND TRIM(name)<>''
        """)
        if r["space"] in result
    }
    pairs = {
        tuple(sorted((m["person_key_a"], m["person_key_b"])))
        for m in validation.merges
        if m["person_key_a"][0] == m["person_key_b"][0]
        and m["person_key_a"] in groups
        and m["person_key_b"] in groups
    }
    if not pairs:
        return result
    counts = Counter(k for pair in pairs for k in pair)
    conflicts = {k for k, count in counts.items() if count > 1}
    busy = {labels[f] for f in disputed if f in labels}
    busy.update(m["person_key"] for m in validation.reassigns)
    members, photos, vectors = defaultdict(set), defaultdict(set), defaultdict(list)
    for r in conn.execute(
        "SELECT space,person_id,syno_face_id,photo_id FROM syno_faces"
    ):
        key = r["space"], r["person_id"]
        if key in counts:
            members[key].add((r["syno_face_id"], r["photo_id"]))
    for r in conn.execute("SELECT space,person_id,photo_id FROM person_photos"):
        key = r["space"], r["person_id"]
        if key in counts:
            photos[key].add(r["photo_id"])
    supported = defaultdict(set)
    for fid, vector in zip(data[0], data[1]):
        key = labels.get(fid)
        if key in counts and fid in native and native[fid] not in supported[key]:
            supported[key].add(native[fid])
            vectors[key].append(vector)
    for key in counts:
        groups[key].update(faces=len(members[key]), photos=len(photos[key]))
    dismissed = _dismissed(conn)
    if dismissed is None:
        return result
    floor = max(
        0.60, settings.crossref.merge_centroid_sim, settings.crossref.min_cohesion
    )
    for pair in sorted(pairs):
        if frozenset(pair) not in dismissed:
            result[pair[0][0]].append(
                _evaluate(
                    pair, groups, members, photos, vectors, conflicts, busy, floor
                )
            )
    return result
