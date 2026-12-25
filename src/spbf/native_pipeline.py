"""One account-wide cleanup barrier between annotation validation and matching."""

import json
import logging
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import group_preview, named_groups, native_outliers, native_persistence, nonfaces
from . import native_review as review
from synopticon.cluster import crossref, graph
from synopticon.db import store
from synopticon.syno import foto

LOG = logging.getLogger("spbf.pipeline")


_REVIEW_TABLES = frozenset({"spbf_native_journal", "spbf_review_members"})


def _annotations(conn, settings, meta, *, review_tables=_REVIEW_TABLES):
    """Only unambiguous native boxes may vote. Never promote a fallback to a new face."""
    labels, native = crossref.label_faces_with_ids(conn, settings)
    boxes = defaultdict(list)
    for row in conn.execute("""
        SELECT s.*, p.synced_at AS photo_sync FROM syno_faces s
        JOIN photos p ON p.space=s.space AND p.id=s.photo_id WHERE p.deleted=0
    """):
        boxes[row["space"], row["photo_id"]].append(row)
    excluded = {r[0] for r in conn.execute("""
        SELECT f.face_id FROM faces f JOIN photos p ON p.space=f.space AND p.id=f.photo_id
        WHERE p.deleted=1
    """)}
    names = crossref._load_person_names(conn)
    named = {
        key for key, name in names.items() if (name or "").strip()
    } & crossref.load_known_persons(conn)
    prior = {
        (r["space"], r["photo_id"], r["syno_face_id"])
        for r in conn.execute("SELECT space, photo_id, syno_face_id FROM spbf_native_journal")
    } if "spbf_native_journal" in review_tables else set()
    for fid, info in meta.items():
        key = info["space"], info["photo_id"]
        box = info["bbox_norm"]
        if (
            not box
            or not review._clip_bbox(box)
            or any(r["synced_at"] < r["photo_sync"] for r in boxes.get(key, ()))
        ):
            excluded.add(fid)
            continue
        overlaps = [
            (r, review._iou(box, (r["x1"], r["y1"], r["x2"], r["y2"]))) for r in boxes.get(key, ())
        ]
        matches = [(r, overlap) for r, overlap in overlaps if overlap >= 0.3]
        if not matches and fid not in labels:
            continue
        if (
            len(matches) != 1
            or matches[0][1] < 0.75
            or labels.get(fid) not in named
            or native.get(fid) != matches[0][0]["syno_face_id"]
            or (matches[0][0]["name"] and matches[0][0]["name"] != names[labels[fid]])
            or (*key, native.get(fid)) in prior
        ):
            excluded.add(fid)
    return labels, native, excluded


def _release_unwritten_assignments(conn, spaces):
    """Discard provisional destinations while retaining the proposal's retry history."""
    for space in spaces:
        rows = conn.execute(
            """
            SELECT m.review_id FROM spbf_review_members m
            WHERE m.space=? AND m.action='assignment' AND m.retired=0
              AND NOT EXISTS (
                  SELECT 1 FROM spbf_native_journal j
                  WHERE j.space=m.space AND j.local_face_id=m.face_id
              )
        """,
            (space,),
        ).fetchall()
        for row in rows:
            # Even an intent can mean the NAS accepted an add. Only reservations
            # that never reached that point are safe to match from scratch.
            key = (space, row["review_id"])
            conn.execute("DELETE FROM spbf_native_groups WHERE space=? AND review_id=?", key)
            conn.execute("DELETE FROM spbf_review_members WHERE space=? AND review_id=?", key)


def _partition(conn, settings, spaces, meta, excluded, *, review_tables=_REVIEW_TABLES):
    ids, vectors = graph.load_fused(conn, settings)
    floor = max(0.5, settings.detection.scrfd_score)
    valid = {
        r["face_id"]
        for r in conn.execute(
            "SELECT face_id, space, det_score FROM faces WHERE det_score BETWEEN ? AND 1",
            (floor,),
        )
        if r["space"] in spaces and crossref._confirmed(meta.get(r["face_id"]))
    }
    valid.difference_update(excluded)
    if "spbf_native_journal" in review_tables:
        valid.difference_update(r[0] for r in conn.execute("SELECT local_face_id FROM spbf_native_journal"))
    if "spbf_review_members" in review_tables:
        valid.difference_update(r[0] for r in conn.execute("SELECT face_id FROM spbf_review_members"))
    keep = np.array([int(f) in valid for f in ids], dtype=bool)
    keep &= np.isclose(np.einsum("ij,ij->i", vectors, vectors), 1, atol=1e-5)
    ids, vectors = ids[keep], vectors[keep]
    # The upstream graph cache keys on IDs and weights, not changed embedding values.
    indices, sims = graph.knn_graph(vectors, settings.clustering.knn_k)
    return ids, vectors, indices, sims


def _match(conn, settings, data, meta, labels, native, excluded, person_photos):
    ids, vectors, indices, sims = data
    if excluded:
        # Remove disputed vertices and all incident edges, including bridges
        # between two clusters. Reuse the original neighbor search.
        keep = np.array([int(f) not in excluded for f in ids], dtype=bool)
        remap = np.full(len(ids), -1, dtype=np.int64)
        remap[keep] = np.arange(keep.sum())
        edges = indices[keep]
        indices = np.where(edges < 0, -1, remap[edges])
        ids, vectors, sims = ids[keep], vectors[keep], sims[keep]
    partition = crossref._cluster_labels(indices, sims, settings)
    tags = {int(f): labels[f] for f in ids if f in labels}
    return crossref._crossref_core(
        ids,
        vectors,
        partition,
        tags,
        settings,
        meta,
        person_photos,
        syno_face_ids={f: native[f] for f in tags},
        known_persons=crossref.load_known_persons(conn),
        one_per_photo=False,
    )


def _key(kind, payload):
    if kind in ("merge", "merge_named"):
        pair = tuple(
            sorted(
                (payload[k]["space"], int(payload[k]["person_id"]))
                for k in ("person_a", "person_b")
            )
        )
        return kind, pair
    if kind == "new_person":
        return kind, tuple(sorted(payload.get("face_ids", [])))
    return (
        kind,
        payload.get("space"),
        payload.get("face_id"),
        payload.get("person_id"),
        payload.get("syno_face_id"),
        payload.get("from_person_id"),
    )


def _invalidate(conn, spaces):
    previous = {}
    for row in conn.execute("""
        SELECT item_id,kind,payload_json FROM review_queue WHERE status='pending'
        AND kind IN ('assign','low_confidence','new_person','reassign') ORDER BY item_id
    """).fetchall():
        try:
            p = json.loads(row["payload_json"])
        except (ValueError, TypeError):
            p = {}
        if row["kind"] == "new_person":
            ids = p.get("face_ids", [])
            if ids:
                marks = ",".join("?" for _ in ids)
                represented = {
                    r[0]
                    for r in conn.execute(
                        f"SELECT DISTINCT space FROM faces WHERE face_id IN ({marks})",
                        tuple(ids),
                    )
                }
                if represented and not represented.intersection(spaces):
                    continue
        elif p.get("space") and p["space"] not in spaces:
            continue
        previous.setdefault(_key(row["kind"], p), row["item_id"])
        conn.execute(
            "UPDATE review_queue SET status='superseded' WHERE item_id=?",
            (row["item_id"],),
        )
    return previous


def _invalidate_merges(conn, spaces, previous):
    """Refresh pending pairs atomically with the post-cleanup match."""
    rows = conn.execute("""
        SELECT item_id,kind,payload_json FROM review_queue
        WHERE status='pending' AND kind IN ('merge','merge_named') ORDER BY item_id
    """).fetchall()
    for row in rows:
        try:
            key = _key(row["kind"], json.loads(row["payload_json"]))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(space in spaces for space, _ in key[1]):
            continue
        previous.setdefault(key, row["item_id"])
        conn.execute(
            "UPDATE review_queue SET status='superseded' WHERE item_id=? AND status='pending'",
            (row["item_id"],),
        )


def _persist(conn, settings, result, previous):
    run = native_persistence.persist_clustering(conn, settings, result)
    # Revalidated claims retain their retry history. Never copy a stale score,
    # mapping or proposal payload into the current run.
    for row in conn.execute("SELECT * FROM review_queue WHERE run_id=?", (run,)).fetchall():
        old = previous.get(_key(row["kind"], json.loads(row["payload_json"])))
        if old is not None:
            conn.execute(
                """
                UPDATE review_queue SET run_id=?, payload_json=?, confidence=?, status='pending',
                    created_at=? WHERE item_id=? AND status='superseded'
            """,
                (run, row["payload_json"], row["confidence"], row["created_at"], old),
            )
            conn.execute("DELETE FROM review_queue WHERE item_id=?", (row["item_id"],))
    return run


def _refresh(conn, client, space, photo):
    """Replace both local tag projections from the same targeted read."""
    faces = foto.list_item_faces(client, space, photo)
    now = store.now()
    conn.execute("DELETE FROM syno_faces WHERE space=? AND photo_id=?", (space, photo))
    conn.execute("DELETE FROM person_photos WHERE space=? AND photo_id=?", (space, photo))
    for f in faces:
        conn.execute(
            """
            INSERT INTO syno_faces(space,syno_face_id,photo_id,person_id,name,x1,y1,x2,y2,synced_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
            (space, f.face_id, photo, f.person_id, f.name, *f.bbox.as_tuple(), now),
        )
        if f.person_id:
            conn.execute(
                """
                INSERT INTO person_photos(space,person_id,photo_id,synced_at)
                VALUES (?,?,?,?) ON CONFLICT DO NOTHING
            """,
                (space, f.person_id, photo, now),
            )
    conn.commit()


def _outliers(conn, settings, data, validation, space, policy, labels, native, disputed, run):
    ids, vectors, _, _ = data
    mapping = {
        int(ids[pos]): (cid, len(c.members), c.cohesion, c.mapped_person)
        for cid, c in validation.clusters.items()
        for pos in c.members
    }
    names = crossref._load_person_names(conn)
    scores = {
        r["face_id"]: r["det_score"]
        for r in conn.execute("SELECT face_id,det_score FROM faces WHERE space=?", (space,))
    }
    return list(
        native_outliers._select(
            run,
            space,
            policy.outliers,
            settings.crossref.min_cohesion,
            ids,
            vectors,
            labels,
            native,
            names,
            scores,
            mapping,
            disputed,
        )
    )


def _simulate_cleanup(conn, planned, person_photos):
    """Project removals only in memory. A second box can retain a photo tag."""
    for space, entries in planned.items():
        moved = defaultdict(set)
        for e in entries:
            moved[e["photo_id"], e["source"]["person_id"]].add(e["source"]["face_id"])
        for (photo, person), removed in moved.items():
            present = {
                r[0]
                for r in conn.execute(
                    """
                SELECT syno_face_id FROM syno_faces WHERE space=? AND photo_id=? AND person_id=?
            """,
                    (space, photo, person),
                )
            }
            if present and present <= removed:
                person_photos.discard((space, person, photo))


def _recover(conn, client, space, policy, excluded):
    """Finish only journaled native adds. Never replay a label dispute or direct assignment."""
    entries = []
    used = failed = 0
    rows = conn.execute(
        """
        SELECT j.*, q.kind, q.run_id, q.payload_json
        FROM spbf_native_journal j JOIN review_queue q ON q.item_id=j.review_id
        WHERE j.space=? AND j.state IN ('intent','added','separating')
          AND q.status IN ('pending','superseded')
          AND (q.kind='new_person' OR (q.kind IN ('assign','low_confidence') AND EXISTS (
              SELECT 1 FROM spbf_review_members m WHERE m.review_id=j.review_id
              AND m.face_id=j.local_face_id AND m.space=j.space
              AND m.action='assignment' AND m.retired=0)))
        ORDER BY j.updated_at, j.review_id
    """,
        (space,),
    ).fetchall()
    for row in rows:
        rid, fid, photo = row["review_id"], row["local_face_id"], row["photo_id"]
        if fid in excluded:
            continue
        faces = review._source_faces(conn, {"face_id": fid}, "assign", None)
        if not faces or faces[0][1:3] != (space, photo):
            continue
        target = review._group_person(conn, rid, space)
        outcome = "write"
        if review._backing_off(conn, rid, space):
            outcome = "retry_backoff"
        elif used >= policy.max_writes:
            outcome = "write_budget"
        blocked = [review.SWITCHES[k] for k in ("write", "native_review") if not getattr(policy, k)]
        entries.append(
            {
                "review_id": rid,
                "kind": row["kind"],
                "space": space,
                "mode": "unnamed_group",
                "recovery": True,
                "local_face_id": fid,
                "photo_id": photo,
                "confidence": None,
                "auto_assign_eligible": False,
                "blocked_by": blocked,
                "outcome": outcome,
                "target": {"group_id": target} if target else {"new_group": True},
            }
        )
        if not policy.native_review or outcome != "write":
            continue
        used += 1
        if client is None:
            continue
        try:
            if target and not review._unnamed(client, space, target):
                raise RuntimeError("Interrupted destination changed")
            review._apply_unknown_face(
                conn, client, rid, fid, space, photo, faces[0][3], target, None, recovery=True
            )
            review._clear_failure(conn, rid, space)
            original = review._source_faces(
                conn, json.loads(row["payload_json"]), row["kind"], row["run_id"]
            )
            if not review._pending_faces(conn, rid, original):
                review._set_status(conn, rid, "applied")
        except Exception as exc:
            failed += 1
            review._record_failure(conn, rid, space, exc)
            LOG.exception("Could not reconcile native add %s in %s", rid, space)
    return entries, used, failed


def _group_conflict(conn, ids, meta, policy, anchors=()):
    """Check all members before any part of an unnamed group can be queued."""
    photos = [(meta[f]["space"], meta[f]["photo_id"]) for f in ids]
    photos.extend((a["space"], a["photo_id"]) for a in anchors)
    if len(set(photos)) != len(photos):
        return "same_photo"
    if len(photos) > policy.max_faces_per_group:
        return "oversized"
    if len({space for space, _ in photos}) > 1:
        return "multiple_spaces"
    evidence = []
    members = [*ids, *(a["local_face_id"] for a in anchors)]
    for fid, (space, photo) in zip(members, photos, strict=True):
        face = review.ReviewFace(0, fid, photo, None)
        vectors = review._evidence(conn, face, space, None)
        if not vectors or (evidence and vectors.keys() != evidence[0].keys()):
            return "incompatible_embeddings"
        if any(not (vectors[k] @ other[k] >= review.REVIEW_COSINE)
               for other in evidence for k in vectors):
            return "weak_pair"
        evidence.append(vectors)
    return None


def _route_unknowns(conn, fresh, labels, meta, policy):
    """Keep infrequent unknowns in local clustering without seeding native review."""
    blocked, deferred = {}, {}
    fresh.new_persons.clear()
    for cluster in fresh.clusters.values():
        members = sorted(int(fresh.face_ids[pos]) for pos in cluster.members)
        unknown = [f for f in members if f not in labels and f not in fresh.predicted_person]
        if not unknown:
            continue
        if len(unknown) != len(members):
            deferred.update(dict.fromkeys(unknown, "mixed_cluster"))
            continue
        reason = _group_conflict(conn, members, meta, policy) if len(members) > 1 else None
        if reason:
            blocked.update(dict.fromkeys(members, reason))
            continue
        # The conflict check guarantees one distinct photo per face in one space.
        if len(members) < policy.review_min_photos:
            deferred.update(dict.fromkeys(members, "below_review_minimum"))
            continue
        payload = {"face_ids": members[:20], "size": len(members),
                   "photo_count": len(members), "suggested_name": None}
        fresh.new_persons.append({"kind": "new_person", "payload": payload, "confidence": None})
    return blocked, deferred


def _continue_groups(conn, fresh, previous, policy, meta, projected, blocked, deferred):
    """Reconnect an unambiguous surviving cluster to its original review and destination."""
    owners = defaultdict(set)
    completed = {}
    for row in conn.execute("""
        SELECT q.item_id, q.run_id, q.payload_json FROM review_queue q
        WHERE q.kind='new_person' AND q.status='superseded'
        AND EXISTS (SELECT 1 FROM spbf_native_journal j WHERE j.review_id=q.item_id)
    """):
        rid = row["item_id"]
        for fid, *_ in review._source_faces(
            conn, json.loads(row["payload_json"]), "new_person", row["run_id"]
        ):
            owners[fid].add(rid)
        completed[rid] = conn.execute(
            """
            SELECT local_face_id, space, photo_id, state FROM spbf_native_journal WHERE review_id=?
        """,
            (rid,),
        ).fetchall()
    if not owners:
        return set()
    assigned = {a["payload"]["face_id"] for a in fresh.assigns}
    by_review = defaultdict(list)
    claimed = set()
    for cluster in fresh.clusters.values():
        ids = sorted(int(fresh.face_ids[pos]) for pos in cluster.members)
        matches = set().union(*(owners[f] for f in ids if f in owners))
        if not matches or cluster.labeled_total:
            continue
        claimed.update(ids)
        for rid in matches:
            by_review[rid].append(ids)
    # A renamed, split or interrupted destination must not silently get another seed.
    fresh.new_persons = [
        p for p in fresh.new_persons if claimed.isdisjoint(p["payload"]["face_ids"])
    ]
    for rid, parts in by_review.items():
        if len(parts) != 1:
            continue
        ids = parts[0]
        if assigned.intersection(ids) or any(owners[f] - {rid} for f in ids):
            continue
        anchors = completed[rid]
        if any(
            a["state"] != "complete" and (rid, a["space"], a["local_face_id"]) not in projected
            for a in anchors
        ):
            continue
        if len(ids) + len(anchors) < policy.review_min_photos:
            continue
        if any(f in blocked or f in fresh.predicted_person for f in ids):
            continue
        reason = _group_conflict(conn, ids, meta, policy, anchors)
        if reason:
            blocked.update(dict.fromkeys(ids, reason))
            continue
        space = meta[ids[0]]["space"]
        if not review._group_person(conn, rid, space) and not any(
            (rid, space, anchor["local_face_id"]) in projected for anchor in anchors
        ):
            continue
        payload = {
            "face_ids": ids[:20],
            "size": len(ids),
            "photo_count": len(ids) + len(anchors),
            "suggested_name": None,
            "continuation": True,
        }
        for fid in ids:
            deferred.pop(fid, None)
        previous[_key("new_person", payload)] = rid
        fresh.new_persons.append({"kind": "new_person", "payload": payload, "confidence": None})
    return claimed


def _disputed_faces(conn, validation, spaces, meta):
    disputed = {p["payload"]["face_id"] for p in validation.reassigns}
    # A dismissed identity dispute must not return through the outlier path
    # when a later run no longer predicts the same alternative.
    for row in conn.execute("""
        SELECT payload_json FROM review_queue WHERE kind='reassign' AND status='hidden'
    """):
        p = json.loads(row["payload_json"])
        if p.get("space") in spaces and p.get("face_id") in meta:
            disputed.add(p["face_id"])
    return disputed


def _group_summary(plan, cluster_by_face, predicted_clusters):
    """Explain new unnamed destinations using the partition before routing."""
    origins = defaultdict(int)
    singles = set()
    for group in plan["summary"]["groups"]:
        if not group["target"].get("new_group"):
            continue
        if sum(group["outcomes"].values()) > 1:
            origins["multi_face_groups"] += 1
        else:
            singles.add(group["review_id"])
    for entry in plan["faces"]:
        if entry["mode"] != "unnamed_group" or entry["review_id"] not in singles:
            continue
        cluster = cluster_by_face.get(entry["local_face_id"])
        if entry["kind"] != "new_person":
            reason = "assignment_review"
        elif cluster is None:
            reason = "no_fresh_cluster"
        elif len(cluster.members) == 1:
            reason = "isolated"
        elif cluster.labeled_total:
            reason = "labelled_cluster"
        elif cluster.cluster_id in predicted_clusters:
            reason = "competing_prediction"
        else:
            reason = "below_review_minimum"
        origins[reason] += 1
    return dict(origins)


def _phases(conn, settings, spaces, policy, client, persist):
    meta = crossref._load_face_meta(conn)
    assessments, excluded = nonfaces.assess(conn, settings, spaces, meta)
    recovery = {space: _recover(conn, client, space, policy, excluded) for space in spaces}
    _release_unwritten_assignments(conn, spaces)
    labels, native, uncertain = _annotations(conn, settings, meta)
    uncertain.update(excluded)
    data = _partition(conn, settings, spaces, meta, uncertain)
    person_photos = crossref._load_person_photos(conn)
    validation = _match(conn, settings, data, meta, labels, native, set(), person_photos)
    previous = _invalidate(conn, spaces)
    disputed = _disputed_faces(conn, validation, spaces, meta)
    cleanup = replace(validation, assigns=[], new_persons=[], merges=[])
    run = _persist(conn, settings, cleanup, previous)
    if client is not None:
        conn.commit()
    plans, stats = {}, {}
    for space in spaces:
        candidates = _outliers(
            conn,
            settings,
            data,
            validation,
            space,
            policy,
            labels,
            native,
            disputed,
            run,
        )
        disputed.update(o.fid for o in candidates)
        _, used, failed = recovery[space]
        budget = replace(policy, max_writes=policy.max_writes - used)
        plans[space] = review.preview(conn, space, budget, run_id=run, candidates=candidates)
        plans[space]["max_writes"] = policy.max_writes
        plans[space]["non_faces"] = assessments[space]
        if client is not None:
            stats[space] = review.process(
                conn, client, space, budget, run_id=run, candidates=candidates
            )
            stats[space]["face_writes"] += used
            stats[space]["failed"] += failed

    named = named_groups.preview(conn, settings, validation, data, labels, native, disputed, spaces)
    planned = {
        space: [
            e
            for e in plan["faces"]
            if e["outcome"] == "write" and set(e["blocked_by"]) <= {"SPBF_WRITE_ENABLED"}
        ]
        for space, plan in plans.items()
    }
    # Quarantine every suspect even when disabled, stale, over budget or failed.
    affected = {(meta[f]["space"], meta[f]["photo_id"]) for f in disputed}
    if client is not None:
        attempted = {(space, e["photo_id"]) for space, entries in planned.items() for e in entries}
        # Stale candidates may free budget for later attempts beyond the preview.
        attempted.update(
            (row["space"], row["photo_id"])
            for row in conn.execute("SELECT space,photo_id FROM spbf_native_journal")
        )
        for space, photo in sorted(affected & attempted):
            try:
                _refresh(conn, client, space, photo)
            except Exception:
                conn.rollback()
                stats[space]["failed"] += 1
                disputed.update(
                    f for f, m in meta.items() if (m["space"], m["photo_id"]) == (space, photo)
                )
                LOG.exception("Could not refresh %s photo %s", space, photo)
        if affected & attempted:
            old_labels, old_native = labels, native
            labels, native, uncertain = _annotations(conn, settings, meta)
            disputed.update(uncertain)
            disputed.update(
                f
                for f in meta
                if old_labels.get(f) != labels.get(f) or old_native.get(f) != native.get(f)
            )
            person_photos = crossref._load_person_photos(conn)
    else:
        _simulate_cleanup(conn, planned, person_photos)

    fresh = _match(conn, settings, data, meta, labels, native, disputed, person_photos)
    fresh.reassigns.clear()
    for item in fresh.assigns:
        payload = item["payload"]
        payload["detector"] = meta[payload["face_id"]]["detector"]
    # Model successful recovery without changing the journal or inventing a native ID.
    projected = {
        (e["review_id"], space, e["local_face_id"])
        for space, (entries, _, _) in recovery.items()
        for e in entries
        if client is None and policy.native_review and e["outcome"] == "write"
    }
    minimum = max(policy.review_min_photos, settings.crossref.new_person_min_photos,
                  settings.crossref.new_person_min_faces)
    unknown_policy = replace(policy, review_min_photos=minimum)
    blocked, deferred = _route_unknowns(conn, fresh, labels, meta, unknown_policy)
    claimed = _continue_groups(conn, fresh, previous, unknown_policy, meta, projected, blocked, deferred)
    _invalidate_merges(conn, spaces, previous)
    fresh_run = _persist(conn, settings, fresh, previous)
    # Calibration needs the original partition including the disputed examples.
    params = json.loads(
        conn.execute(
            "SELECT params_json FROM cluster_runs WHERE run_id=?", (fresh_run,)
        ).fetchone()[0]
    )
    params["validation_run_id"] = run
    conn.execute(
        "UPDATE cluster_runs SET params_json=? WHERE run_id=?",
        (json.dumps(params), fresh_run),
    )
    if client is not None or persist:
        conn.commit()
    for plan in plans.values():
        plan["unknown_review"] = {
            "min_photos": minimum,
            "deferred_faces": 0,
        }
        plan["skipped_detections"] = []
        plan["blocked_review_groups"] = []
    cluster_by_face = {}
    predicted_clusters = set()
    for cluster in fresh.clusters.values():
        per_space = defaultdict(list)
        for pos in cluster.members:
            fid = int(fresh.face_ids[pos])
            cluster_by_face[fid] = cluster
            if fid in fresh.predicted_person:
                predicted_clusters.add(cluster.cluster_id)
            if fid in blocked:
                per_space[meta[fid]["space"]].append(fid)
        for space, ids in per_space.items():
            plans[space]["blocked_review_groups"].append({
                "cluster_id": int(cluster.cluster_id),
                "reason": blocked[ids[0]],
                "local_face_ids": ids,
                "photo_count": len({meta[f]["photo_id"] for f in ids}),
                "cohesion": float(cluster.cohesion) if cluster.cohesion is not None else None,
            })
    if client is None and not persist:
        group_preview.populate(conn, plans, data, meta, policy, claimed)
    floor = max(0.5, settings.detection.scrfd_score)
    for row in conn.execute("SELECT face_id, det_score FROM faces"):
        fid = row["face_id"]
        info = meta.get(fid)
        if not info or info["space"] not in plans or fid in labels:
            continue
        if fid in blocked:
            reason = "review_group_" + blocked[fid]
        elif fid in deferred:
            reason = deferred[fid]
            plans[info["space"]]["unknown_review"]["deferred_faces"] += 1
        elif fid in uncertain:
            reason = "unresolved_annotation_or_box"
        elif not crossref._confirmed(info) or not floor <= (row["det_score"] or 0) <= 1:
            reason = "weak_detection"
        else:
            continue
        plans[info["space"]]["skipped_detections"].append(
            dict(local_face_id=fid, photo_id=info["photo_id"], detector=info["detector"],
                 reason=reason)
        )
    for space, plan in plans.items():
        used = (
            stats[space]["face_writes"]
            if client is not None
            else len(planned[space]) + recovery[space][1]
        )
        remaining = replace(
            policy, max_writes=max(0, policy.max_writes - used), outlier_review=False
        )
        plan["named_groups"] = named[space]
        for pair in named[space]:
            if "source" in pair:
                pair["fits_budget"] = pair["source"]["faces"] <= min(
                    remaining.max_writes, remaining.max_faces_per_group
                )
        matches = review.preview(conn, space, remaining, run_id=fresh_run, candidates=[])
        plan["faces"][:0] = recovery[space][0]
        plan["faces"].extend(matches["faces"])
        for entry in plan["faces"]:
            info = meta.get(entry.get("local_face_id"))
            if info:
                entry["detector"] = info["detector"]
        plan["summary"] = review._summary(plan["faces"])
        plan["summary"]["review_grouping"] = _group_summary(plan, cluster_by_face, predicted_clusters)
        if client is not None:
            writes = review.process(conn, client, space, remaining, run_id=fresh_run, candidates=[])
            for key, count in writes.items():
                stats[space][key] += count
    return plans, stats


def invoke(conn, settings, spaces, policy, client=None, *, persist=False):
    if not policy.write:
        client = None
    review._journal(conn)
    try:
        plans, stats = _phases(conn, settings, spaces, policy, client, persist)
    finally:
        if client is None:
            conn.rollback()
    for space, plan in plans.items():
        path = Path(settings.storage.data_dir) / f"spbf-preview-{space}.json"
        review._write_json(path, plan)
        if "recovered_review_groups" in plan:
            group_preview.write_html(path.with_suffix(".html"), settings.storage.crops_dir,
                                     space, plan["recovered_review_groups"])
        for mode, summary in plan["summary"]["modes"].items():
            LOG.info(
                "Preview space=%s mode=%s blocked_by=%s outcomes=%s",
                space,
                mode,
                ",".join(summary["blocked_by"]) or "none",
                dict(summary["outcomes"]),
            )
        LOG.info("Planned %d faces in %s, deferred %d unknown faces locally (minimum %d photos)",
                 len(plan["faces"]), space, plan["unknown_review"]["deferred_faces"],
                 plan["unknown_review"]["min_photos"])
    if stats:
        print(json.dumps(stats, sort_keys=True))
    return int(any(s["failed"] for s in stats.values()))


def calibrate_routing(conn, settings, space, policy, floors=None, *, seed=42):
    """Hide identity evidence before scoring new-face proposals in memory."""
    from synopticon.eval.holdout import _stratified_mask

    meta = crossref._load_face_meta(conn)
    labels, native, excluded = _annotations(conn, settings, meta)
    spaces = settings.nas.spaces
    _, rejected = nonfaces.assess(conn, settings, spaces, meta)
    excluded.update(rejected)
    data = _partition(conn, settings, spaces, meta, excluded)
    truth = {int(f): labels[f] for f in data[0] if f in labels}
    cohort_labels = {f: pk for f, pk in truth.items() if pk[0] == space}
    masked = _stratified_mask(cohort_labels, 0.2, seed)
    visible = {f: pk for f, pk in truth.items() if f not in masked}
    photos = crossref._load_person_photos(conn)
    photos.difference_update((*truth[f], meta[f]["photo_id"]) for f in masked)
    validation = _match(conn, settings, data, meta, visible, native, set(), photos)
    disputed = _disputed_faces(conn, validation, spaces, meta)
    for configured_space in spaces:
        outliers = _outliers(
            conn, settings, data, validation, configured_space, policy, visible, native,
            disputed, None,
        )
        disputed.update(o.fid for o in outliers)
    result = _match(conn, settings, data, meta, visible, native, disputed, photos)
    predictions = {}
    winners, _ = native_persistence.select_proposals(conn, settings, result.assigns)
    for item in winners:
        p = item["payload"]
        fid = p["face_id"]
        if fid in masked:
            route = "nearest" if "nearest_person" in p else "cluster"
            predictions[fid] = (route, item["confidence"], item["person_key"] == truth[fid])
    metrics = []
    for detector in sorted({meta[f]["detector"] for f in masked}):
        cohort = [f for f in masked if meta[f]["detector"] == detector]
        for route in ("cluster", "nearest"):
            scores = [predictions[f] for f in cohort if f in predictions
                      and predictions[f][0] == route]
            configured = policy.assignment_floors.get(f"{space}:{route}:{detector}")
            sweep = set(floors or (0.0, 0.7, 0.8, 0.9, 0.95))
            if configured is not None:
                sweep.add(configured)
            for floor in sorted(sweep):
                kept = [right for _, score, right in scores if score >= floor]
                metrics.append(dict(detector=detector, route=route, floor=floor,
                                    masked=len(cohort), accepted=len(kept),
                                    precision=sum(kept) / len(kept) if kept else None,
                                    coverage=len(kept) / len(cohort)))
    return metrics
