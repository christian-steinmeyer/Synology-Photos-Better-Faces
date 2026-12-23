"""Persist headless phases within the caller's transaction."""

import json

from synopticon.cluster import crossref
from synopticon.config import Settings
from synopticon.db import Connection, store
from synopticon.progress import get_emitter


def select_proposals(conn, settings, items, *, existing=None):
    """Filter before choosing photo winners. Only live queues have prior claims."""
    hidden_mode = settings.crossref.hidden_persons
    hidden = crossref.load_hidden_persons(conn) if hidden_mode != "suggest" else set()
    hidden_skipped = 0
    eligible = []
    for item in items:
        kind = item["kind"]
        pk = item["person_key"]
        if kind not in settings.crossref.proposal_kinds:
            continue
        if existing is not None:
            seen = existing["reassign" if kind == "reassign" else "assign"]
            if ((item["payload"]["face_id"], pk[1]) in seen
                    or crossref._photo_person(item) in existing["photo_person"]):
                continue
        if pk in hidden and crossref._suppressed_for_hidden(kind, hidden_mode):
            hidden_skipped += 1
            continue
        eligible.append(item)
    return crossref._one_per_photo(eligible), hidden_skipped


def persist_clustering(conn: Connection, settings: Settings, result: crossref.ClusterResult) -> int:
    """Adapt crossref.run_clustering persistence for rollback-only previews and phased writes."""
    emitter = get_emitter()
    face_ids = result.face_ids
    emitter.phase("cluster.persist")
    names = crossref._load_person_names(conn)

    def name_of(pk: crossref.PersonKey) -> str | None:
        return names.get(pk)

    existing = crossref._existing_identities(conn)
    enabled = set(settings.crossref.proposal_kinds)
    ts = store.now()

    params = {
        "clustering": settings.clustering.model_dump(),
        "crossref": settings.crossref.model_dump(),
    }
    cur = conn.execute(
        "INSERT INTO cluster_runs (params_json, created_at) VALUES (?, ?)",
        (json.dumps(params), ts),
    )
    run_id = int(cur.lastrowid)

    # clusters + cluster_members
    for done, cid in enumerate(sorted(result.clusters)):
        emitter.progress("cluster.persist", done, len(result.clusters))
        info = result.clusters[cid]
        mapped = info.mapped_person
        conn.execute(
            "INSERT INTO clusters (run_id, cluster_id, size, mapped_person_id, "
            "map_space, vote_fraction, labeled_count, cohesion) VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                cid,
                len(info.members),
                mapped[1] if mapped else None,
                mapped[0] if mapped else None,
                info.vote_fraction,
                info.labeled_total,
                info.cohesion,
            ),
        )
        for pos in info.members:
            conn.execute(
                "INSERT INTO cluster_members (run_id, cluster_id, face_id) VALUES (?,?,?)",
                (run_id, cid, int(face_ids[pos])),
            )

    winners, hidden_skipped = select_proposals(
        conn, settings, [*result.assigns, *result.reassigns], existing=existing
    )
    assigns, reassigns = crossref._split_kinds(winners)
    for item in sorted(assigns, key=lambda x: x["payload"]["face_id"]):
        pk = item["person_key"]
        payload = dict(item["payload"])
        payload["person_name"] = name_of(pk)
        conn.execute(
            "INSERT INTO review_queue (run_id, kind, payload_json, confidence, created_at) "
            "VALUES (?,?,?,?,?)",
            (run_id, item["kind"], json.dumps(payload), item["confidence"], ts),
        )

    for item in sorted(reassigns, key=lambda x: x["payload"]["face_id"]):
        pk = item["person_key"]
        payload = dict(item["payload"])
        payload["person_name"] = name_of(pk)
        payload["from_person_name"] = name_of(item["from_person_key"])
        conn.execute(
            "INSERT INTO review_queue (run_id, kind, payload_json, confidence, created_at) "
            "VALUES (?,?,?,?,?)",
            (run_id, "reassign", json.dumps(payload), item["confidence"], ts),
        )

    for item in result.new_persons:
        key = tuple(sorted(item["payload"]["face_ids"]))
        if "new_person" not in enabled or key in existing["new_person"]:
            continue
        existing["new_person"].add(key)
        conn.execute(
            "INSERT INTO review_queue (run_id, kind, payload_json, confidence, created_at) "
            "VALUES (?,?,?,?,?)",
            (run_id, "new_person", json.dumps(item["payload"]), None, ts),
        )

    for item in result.merges:
        a, b = item["person_key_a"], item["person_key_b"]
        key = tuple(sorted([a, b]))
        name_a, name_b = name_of(a), name_of(b)
        # Joining two already-named people destroys a human label and is
        # irreversible — split it into a distinct, more strictly gated kind.
        kind = "merge_named" if (name_a or "").strip() and (name_b or "").strip() else "merge"
        if kind not in enabled or key in existing["merge"]:
            continue
        existing["merge"].add(key)
        payload = item["payload"]
        payload["person_a"]["name"] = name_a
        payload["person_b"]["name"] = name_b
        conn.execute(
            "INSERT INTO review_queue (run_id, kind, payload_json, confidence, created_at) "
            "VALUES (?,?,?,?,?)",
            (run_id, kind, json.dumps(payload), None, ts),
        )

    emitter.progress("cluster.persist", len(result.clusters), len(result.clusters))
    queue_inserts = conn.execute(
        "SELECT COUNT(*) FROM review_queue WHERE run_id = ?", (run_id,)
    ).fetchone()[0]
    emitter.log(
        "info",
        f"cluster run {run_id}: {len(result.clusters)} cluster(s) stored, "
        f"{queue_inserts} new review item(s) queued (cross-run duplicates skipped)",
        phase="cluster.persist",
    )
    if hidden_skipped:
        emitter.log(
            "info",
            f"cluster run {run_id}: {hidden_skipped} suggestion(s) for people hidden in "
            f"Synology Photos left out (crossref.hidden_persons = {hidden_mode})",
            phase="cluster.persist",
        )
    emitter.result(
        stats={
            "run_id": run_id,
            "clusters": len(result.clusters),
            "queue_inserts": int(queue_inserts),
            "hidden_skipped": hidden_skipped,
        }
    )
    return run_id
