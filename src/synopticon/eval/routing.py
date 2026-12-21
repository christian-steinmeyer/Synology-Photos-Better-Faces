"""Offline simulation of new-face proposals. No thresholds here authorize writes."""

from collections import Counter
import math
import sqlite3

from ..cluster import crossref, graph
from ..config import Settings
from ..db import Connection
from ..db.dialect import Dialect
from .holdout import _stratified_mask


def _metrics(rows, floors):
    result = {}
    for route in ("cluster", "nearest_person"):
        candidates = [r for r in rows if r["source"] == route]
        curve = []
        for floor in floors:
            kept = [r for r in candidates if r["sweep_candidate"] and r["similarity"] >= floor]
            correct = sum(r["correct"] for r in kept)
            curve.append({
                "floor": floor, "selected": len(kept), "correct": correct,
                "precision": correct / len(kept) if kept else None,
                "coverage": len(kept) / len(rows) if rows else None,
            })
        result[route] = {"proposed": len(candidates), "curve": curve}
    return {"masked": len(rows), "reasons": dict(Counter(r["reason"] for r in rows)),
            "routes": result}


def _decision(meta, score, proposal, truth, known):
    row = {"detector": meta["detector"], "det_score": score, "source": None,
           "sweep_candidate": False, "correct": None, "similarity": None}
    if proposal:
        payload = proposal["payload"]
        target = (payload["space"], payload["person_id"])
        similarity = proposal["confidence"]
        row.update(source="nearest_person" if "nearest_person" in payload else "cluster",
                   correct=target == truth,
                   similarity=similarity if math.isfinite(similarity) else None)
    if score is None or not 0.5 <= score <= 1:
        reason = "skip_detector_score"
        row["det_score"] = score if score is not None and math.isfinite(score) else None
    elif not proposal:
        reason = "review_no_proposal"
    elif target not in known or target[0] != meta["space"]:
        reason = "skip_unresolved_target"
    elif row["similarity"] is None:
        reason = "review_invalid_similarity"
    else:
        reason = "review_uncalibrated"
        row["sweep_candidate"] = True  # Candidate for the hypothetical floor sweep only.
    return {**row, "action": reason.split("_", 1)[0], "reason": reason}


def evaluate(conn: Connection, settings: Settings, fraction, seed, floors, cohorts=None):
    if cohorts is None:
        cohorts = {}
    if not isinstance(cohorts, dict) or any(
        not isinstance(group, list) or any(type(fid) is not int for fid in group)
        for group in cohorts.values()
    ):
        raise ValueError("Expected a JSON object mapping cohort names to face ID lists")
    if not floors or any(not 0 <= f <= 1 for f in floors):
        raise ValueError("Supply similarity floors in [0, 1]")
    ids, vectors = graph.load_fused(conn, settings)
    present = set(map(int, ids))
    labels, matched = crossref.label_faces_with_ids(conn, settings)
    known = crossref.load_known_persons(conn)
    meta = crossref._load_face_meta(conn)
    scores = {int(r["face_id"]): r["det_score"] for r in conn.execute(
        "SELECT face_id, det_score FROM faces")}
    # Photo-only fallback labels may train the model, but cannot verify a box.
    truth = {fid: labels[fid] for fid in matched if fid in present and labels[fid] in known}
    masked = _stratified_mask(truth, fraction, seed)
    rows = []
    if masked:
        training = {fid: pk for fid, pk in labels.items() if fid not in masked}
        tags = crossref._load_person_photos(conn)
        # A retained annotation on the same photo still vetoes a duplicate.
        retained = {(*pk, meta[fid]["photo_id"]) for fid, pk in training.items()}
        tags -= {(*truth[fid], meta[fid]["photo_id"]) for fid in masked} - retained
        indices, sims = graph.knn_graph(vectors, settings.clustering.knn_k)
        clusters = crossref._cluster_labels(indices, sims, settings)
        result = crossref._crossref_core(
            ids, vectors, clusters, training, settings, meta, tags, known_persons=known,
        )
        proposals = {p["payload"]["face_id"]: p for p in result.assigns}
        for fid in sorted(masked):
            decision = _decision(meta[fid], scores[fid], proposals.get(fid), truth[fid], known)
            rows.append({"face_id": fid, "space": meta[fid]["space"], **decision})

    def breakdown(key):
        return {value: _metrics([r for r in rows if r[key] == value], floors)
                for value in sorted({r[key] for r in rows})}

    by_id = {r["face_id"]: r for r in rows}
    by_cohort = {
        name: _metrics([by_id[fid] for fid in set(group) if fid in by_id], floors)
        for name, group in cohorts.items()
    }
    return {"by_cohort": by_cohort, "seed": seed, "mask_fraction": fraction, "matched_live_labels": len(truth),
            "overall": _metrics(rows, floors), "by_detector": breakdown("detector"),
            "by_space": breakdown("space"), "faces": rows}


def read_snapshot(settings: Settings, fraction, seed, floors, cohorts=None):
    if settings.database.backend != "sqlite":
        raise ValueError("Routing evaluation requires a local SQLite snapshot")
    uri = settings.storage.db_path.resolve().as_uri() + "?mode=ro"
    raw = sqlite3.connect(uri, uri=True)
    try:
        raw.row_factory = sqlite3.Row
        raw.execute("BEGIN")
        return evaluate(Connection(raw, Dialect()), settings, fraction, seed, floors, cohorts)
    finally:
        raw.close()
