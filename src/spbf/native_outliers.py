"""Offline selection and corruption scoring for headless outlier review."""
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from synopticon.cluster import crossref, graph


@dataclass(frozen=True)
class Thresholds:
    detection: float = .95
    cluster_size: int = 3
    similarity: float = .20
    retain: int = 10

    @classmethod
    def from_env(cls):
        rule = cls(float(os.getenv("SPBF_OUTLIER_MIN_DETECTION", cls.detection)),
                   int(os.getenv("SPBF_OUTLIER_MIN_CLUSTER_SIZE", cls.cluster_size)),
                   float(os.getenv("SPBF_OUTLIER_MAX_SIMILARITY", cls.similarity)),
                   int(os.getenv("SPBF_OUTLIER_MIN_REMAINING", cls.retain)))
        if not (0 <= rule.detection <= 1 and -1 <= rule.similarity <= 1
                and rule.cluster_size >= 2 and rule.retain >= 1):
            raise ValueError("Invalid outlier review thresholds")
        return rule


@dataclass(frozen=True)
class Outlier:
    run: int
    cluster: int
    fid: int
    native: int
    source: int
    name: str
    similarity: float


def _select(run, space, rule, cohesion, ids, vectors, labels, native, names, scores,
            clusters, excluded, trace=None):
    # Only native face matches count toward the retained population. Compute
    # leave-one-out means with one vector sum per person.
    positions = defaultdict(list)
    for i, fid in enumerate(ids.tolist()):
        key = labels.get(fid)
        if fid in native and key in names and key[0] == space:
            positions[key].append(i)
    candidates = []
    remaining = Counter()
    for key, indices in positions.items():
        remaining[key] = len(indices)
        if trace is None and len(indices) <= rule.retain:
            continue
        total = vectors[indices].sum(axis=0, dtype=np.float64)
        for i in indices:
            fid = int(ids[i])
            if trace is None and (fid in excluded or fid not in clusters):
                continue
            cid, size, tightness, mapped = clusters.get(fid, (None, None, None, None))
            score = scores.get(fid)
            reasons = []
            if fid in excluded:
                reasons.append("reassign_proposed")
            if len(indices) <= rule.retain:
                reasons.append("retention")
            if fid not in clusters:
                reasons.append("no_cluster")
            else:
                if size < rule.cluster_size:
                    reasons.append("cluster_size")
                if tightness is None or not tightness >= cohesion:
                    reasons.append("cohesion")
                if mapped == key:
                    reasons.append("mapped_to_source")
            if not rule.detection <= (score or 0) <= 1:
                reasons.append("detection")
            if reasons and trace is None:
                continue
            similarity = (float(vectors[i] @ (total - vectors[i])) / (len(indices) - 1)
                          if len(indices) > 1 else None)
            if similarity is None or not similarity < rule.similarity:
                reasons.append("similarity")
            if trace is not None and fid in trace:
                trace[fid].update(
                    detection=_finite(score), cluster_size=size, cohesion=_finite(tightness),
                    similarity=_finite(similarity), source_count=len(indices),
                    mapped_to_source=mapped == key, reassign_proposed=fid in excluded,
                    remaining_if_moved=len(indices) - 1, reasons=reasons,
                )
            if not reasons:
                candidates.append(Outlier(run, cid, fid, native[fid], key[1], names[key], similarity))
    for item in sorted(candidates, key=lambda x: (x.similarity, x.fid)):
        key = (space, item.source)
        if trace is not None and item.fid in trace:
            row = trace[item.fid]
            row["remaining_if_moved"] = remaining[key] - 1
            if remaining[key] <= rule.retain:
                row["reasons"].append("retention")
        if remaining[key] > rule.retain:
            remaining[key] -= 1
            yield item


def _finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _unknown_identity(labels, pool):
    """Hide complete identities while retaining their unlabelled cluster members."""
    groups = defaultdict(list)
    for fid in sorted(pool):
        groups[labels[fid]].append(fid)
    if len(groups) < 2:
        return {}, set()
    rng = np.random.default_rng(42)
    # Reserve the largest group as a possible destination. Prefer small holdouts
    # so masking a popular identity does not remove most of the controls.
    ordered = sorted(groups, key=lambda key: (len(groups[key]), key))
    budget = max(1, round(.05 * len(pool)))
    sampled = []
    hidden = set()
    for key in ordered[:-1]:
        hidden.add(key)
        sampled.extend(rng.permutation(groups[key])[:budget - len(sampled)].tolist())
        if len(sampled) == budget:
            break
    targets = [key for key in ordered if key not in hidden]
    return {fid: targets[rng.integers(len(targets))] for fid in sampled}, hidden


def discover(conn, settings, space, rule, *, calibrate=False, diagnostics=None):
    if settings is None:
        from synopticon.config import load_settings
        settings = load_settings()
    run = conn.execute("SELECT MAX(run_id) FROM cluster_runs").fetchone()[0]
    if run is None:
        return {} if calibrate else []
    if calibrate:
        params = conn.execute("SELECT params_json FROM cluster_runs WHERE run_id=?", (run,)).fetchone()
        run = json.loads(params[0]).get("validation_run_id", run)
    clusters = {}
    for r in conn.execute("""
        SELECT m.face_id, c.cluster_id, c.size, c.cohesion, c.map_space, c.mapped_person_id
        FROM cluster_members m JOIN clusters c USING (run_id, cluster_id)
        WHERE m.run_id=?
    """, (run,)):
        clusters[r["face_id"]] = (r["cluster_id"], r["size"], r["cohesion"],
                                   (r["map_space"], r["mapped_person_id"]))
    ids, vectors = graph.load_fused(conn, settings)
    valid = np.isclose(np.einsum("ij,ij->i", vectors, vectors), 1.0, atol=1e-5)
    meta = None
    if settings.detection.validate_annotations:
        from .nonfaces import assess

        meta = crossref._load_face_meta(conn)
        spaces = {info["space"] for info in meta.values()}
        rejected = assess(conn, settings, spaces, meta)[1]
        valid &= np.fromiter((fid not in rejected for fid in ids), dtype=bool, count=len(ids))
    if not valid.all():
        ids, vectors = ids[valid], vectors[valid]
    # Missing members invalidate the saved cohesion after re-extraction.
    surviving = Counter(clusters[f][0] for f in ids if f in clusters)
    clusters = {fid: info for fid, info in clusters.items() if surviving[info[0]] == info[1]}
    labels, native = crossref.label_faces_with_ids(conn, settings)
    present = set(ids)
    labels = {fid: key for fid, key in labels.items() if fid in present}
    native = {fid: sid for fid, sid in native.items() if fid in present}
    names = {(r["space"], r["id"]): r["name"] for r in conn.execute(
        "SELECT space, id, name FROM persons WHERE deleted=0 AND TRIM(name)<>''")}
    scores = {r["face_id"]: r["det_score"] for r in conn.execute(
        "SELECT face_id, det_score FROM faces WHERE space=?", (space,))}

    def select(tags, mapping, covered, trace=None, native_ids=native):
        return list(_select(run, space, rule, settings.crossref.min_cohesion, ids, vectors,
                            tags, native_ids, names, scores, mapping, covered, trace))

    if not calibrate:
        covered = set()
        covered_native = set()
        for row in conn.execute("SELECT payload_json FROM review_queue WHERE kind='reassign' AND status<>'superseded'"):
            payload = json.loads(row["payload_json"])
            if payload.get("space") == space:
                covered.add(payload.get("face_id"))
                covered_native.add(payload.get("syno_face_id"))
        covered.update(fid for fid, sid in native.items() if sid in covered_native)
        return select(labels, clusters, covered)

    from synopticon.eval.corruption import MODES, _photos_after, corrupt

    # Hold the embedding partition fixed, but recompute mappings and competing
    # reassignments after injecting errors so clean labels cannot leak through.
    known = crossref.load_known_persons(conn)
    if meta is None:
        meta = crossref._load_face_meta(conn)
    photos = crossref._load_person_photos(conn)
    partition = np.array([clusters.get(int(f), (-1,))[0] for f in ids])
    pool = [int(f) for f in ids if f in native and f in clusters
            and labels.get(f) in names and labels[f][0] == space]
    modes = (*MODES, "unknown_identity")
    if not pool:
        if diagnostics is not None:
            diagnostics["unknown_identity"] = {"status": "empty_pool", "faces": []}
        return {mode: {"corrupted": 0, "corrupted_moved": 0, "correct": 0, "correct_moved": 0}
                for mode in modes}
    metrics = {}
    for mode in modes:
        hidden = set()
        if mode == "unknown_identity":
            changed, hidden = _unknown_identity(labels, pool)
        else:
            changed = corrupt(labels, pool, ids, vectors, known, .05, 42, mode)
        tags = {**labels, **changed}
        scenario_photos = _photos_after(photos, labels, changed, meta)
        scenario_native = native
        cohort = pool
        if hidden:
            tags = {fid: key for fid, key in tags.items() if key not in hidden}
            scenario_native = {fid: sid for fid, sid in native.items() if fid in tags}
            scenario_photos = {row for row in scenario_photos if row[:2] not in hidden}
            cohort = [fid for fid in pool if fid in tags]
        result = crossref._crossref_core(
            ids, vectors, partition, tags, settings, meta,
            scenario_photos, syno_face_ids=scenario_native, known_persons=known - hidden,
        )
        mapping = {int(ids[i]): (cid, len(c.members), c.cohesion, c.mapped_person)
                   for cid, c in result.clusters.items() for i in c.members}
        covered = {p["payload"]["face_id"] for p in result.reassigns}
        trace = None
        if diagnostics is not None:
            trace = {fid: {"corrupted": fid in changed} for fid in sorted(cohort)}
        moved = select(tags, mapping, covered, trace, scenario_native)
        selected = {item.fid for item in moved}.intersection(cohort)
        if trace is not None:
            for fid, row in trace.items():
                row["selected"] = fid in selected
                row.setdefault("reasons", ["ineligible_source"])
            diagnostics[mode] = {
                "faces": list(trace.values()),
                "reasons_by_cohort": {
                    cohort: dict(Counter(reason for row in trace.values()
                                         if row["corrupted"] == corrupted
                                         for reason in row["reasons"]))
                    for cohort, corrupted in (("correct", False), ("corrupted", True))
                },
                "corrupted_reassign_proposed": len(covered.intersection(changed)),
                "correct_reassign_proposed": len(covered.intersection(cohort).difference(changed)),
            }
            if mode == "unknown_identity":
                diagnostics[mode].update(hidden_identities=len(hidden),
                                         withheld_controls=len(pool) - len(cohort),
                                         status="evaluated" if changed else "insufficient_identities")
        hits = len(selected.intersection(changed))
        metrics[mode] = {"corrupted": len(changed), "corrupted_moved": hits,
                             "correct": len(cohort)-len(changed), "correct_moved": len(selected)-hits}
    return metrics
