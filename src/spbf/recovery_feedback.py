"""Offline evaluation against group judgements from a reviewed validity report."""

import json
import re
from collections import Counter

from . import group_preview


def _read_groups(html, section, ratings):
    start = html.split(f'<h2 id="{section}">', 1)
    if len(start) != 2:
        raise ValueError(f"Missing {section} groups in reviewed validity report")
    entries = start[1].split("<h2 ", 1)[0].split("<article>")[1:]
    if len(entries) != len(ratings):
        raise ValueError(f"Reviewed {section} group count changed")
    result = []
    seen = set()
    for n, (entry, rating) in enumerate(zip(entries, ratings, strict=True), 1):
        members = [
            (int(f), int(p))
            for f, p in re.findall(r"<figcaption>Face (\d+) · Photo (\d+)", entry)
        ]
        if (
            not entry.startswith(f"<h3>Group {n} · ")
            or len(members) != rating["size"]
            or not members
            or len({p for _, p in members}) != len(members)
            or any(f in seen for f, _ in members)
        ):
            raise ValueError(f"Unexpected membership in reviewed {section} group {n}")
        seen.update(f for f, _ in members)
        result.append(members)
    return result


def references(root, space, meta):
    path = root / f"spbf-feedback-{space}.json"
    if not path.exists():
        return {}
    feedback = json.loads(path.read_text(encoding="utf-8"))
    if feedback["account"] != root.name or feedback["space"] != space:
        raise ValueError("Feedback account or space mismatch")
    sections = ("before", "after")
    snapshot = root / f"spbf-reference-{space}.json"
    if snapshot.exists():
        members = json.loads(snapshot.read_text(encoding="utf-8"))
    else:
        html = (root / f"spbf-validity-{space}.html").read_text(encoding="utf-8")
        if f"<p>{space} · " not in html:
            raise ValueError("Reviewed report space mismatch")
        members = {s: _read_groups(html, s, feedback[s]) for s in sections}
    result = {}
    for section in sections:
        for i, (group, rating) in enumerate(
            zip(members[section], feedback[section], strict=True), 1
        ):
            if len(group) != rating["size"] or len({f for f, _ in group}) != len(group):
                raise ValueError("Feedback does not match saved group sizes")
            for fid, pid in group:
                if fid in meta and (meta[fid]["space"], meta[fid]["photo_id"]) != (
                    space,
                    pid,
                ):
                    raise ValueError("Reviewed face and photo no longer match")
            result[f"{section}-{i}"] = (rating["label"], {f for f, _ in group})
    if not snapshot.exists():
        group_preview.write_private(snapshot, json_dump, members)
    return result


def json_dump(out, members):
    json.dump(members, out)


def evaluate(refs, groups, decisions, eligibility):
    """Report overlaps separately from one-to-one majority matches."""
    destinations = {f: i for i, g in enumerate(groups, 1) for f in g}
    prior = {
        f: key
        for key, (_, members) in refs.items()
        if key.startswith("before-")
        for f in members
    }
    details = {}
    for key, (label, source) in refs.items():
        overlaps = Counter(destinations[f] for f in source if f in destinations)
        best, count = overlaps.most_common(1)[0] if overlaps else (None, 0)
        size = len(groups[best - 1]) if best else 0
        details[key] = {
            "label": label,
            "size": len(source),
            "core_status": dict(
                Counter(eligibility.get(f, "outside_current_partition") for f in source)
            ),
            "retained": sum(overlaps.values()),
            "destinations": dict(sorted(overlaps.items())),
            "best_group": best,
            "best_overlap": count,
            "other_faces_in_best": size - count,
            "majority_match": 2 * count > len(source) and 2 * count > size,
            "fragmented": len(overlaps) > 1,
            "losses": dict(
                Counter(
                    decisions.get(f, "outside_current_partition")
                    for f in source
                    if f not in destinations
                )
            ),
        }
    before = [v for k, v in details.items() if k.startswith("before-")]
    positives = [r for r in before if r["label"] == "person"]
    hits = sum(r["majority_match"] for r in positives)
    unwanted = sum(r["majority_match"] for r in before if r["label"] != "person")
    return {
        "reference_groups": details,
        "output_origins": [
            dict(Counter(prior.get(f, "unreviewed") for f in g)) for g in groups
        ],
        "person_groups": len(positives),
        "recovered": hits,
        "unwanted_retained": unwanted,
        "unmatched_outputs": len(groups) - hits - unwanted,
        "majority_recall": hits / len(positives) if positives else None,
        "matched_precision": hits / (hits + unwanted) if hits + unwanted else None,
    }
