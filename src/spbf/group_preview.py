"""Read-only subgroup suggestions, independent of review routing and write budgets."""

import base64
import logging
import os
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from . import subgroups

LOG = logging.getLogger(__name__)


def _floors():
    try:
        floors = {
            float(v)
            for v in os.getenv("SPBF_PREVIEW_RECOVERY_FLOORS", "0.60,0.55").split(",")
        }
        if not 1 <= len(floors) <= 10 or not all(0 <= v <= 1 for v in floors):
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "SPBF_PREVIEW_RECOVERY_FLOORS requires 1–10 comma-separated values in [0, 1]"
        ) from exc
    return sorted(floors, reverse=True)


def populate(conn, plans, data, meta, policy, claimed):
    # The fresh graph drops disputed faces and renumbers vertices. Look up
    # surviving IDs in the original graph so no edge can change endpoints.
    ids, _, indices, sims = data
    positions = {int(fid): i for i, fid in enumerate(ids)}
    photos = [meta[int(fid)]["photo_id"] for fid in ids]
    floors = _floors()
    for space, plan in plans.items():
        score = subgroups.pair_scores(conn, ids, photos, space)
        trials = []
        for floor in floors:
            groups = []

            def compatible(i, j, floor=floor, score=score):
                return photos[i] != photos[j] and score(min(i, j), max(i, j)) >= floor

            for source in plan["blocked_review_groups"]:
                members = source["local_face_ids"]
                if (
                    not claimed.isdisjoint(members)
                    or len(members) < policy.review_min_photos
                ):
                    continue
                vertices = [positions[f] for f in members]
                for part in subgroups.subdivide(
                    vertices, indices, sims, compatible, policy.max_faces_per_group
                ):
                    if len(part) < policy.review_min_photos:
                        continue
                    groups.append(
                        {
                            "cluster_id": source["cluster_id"],
                            "reason": source["reason"],
                            "local_face_ids": [int(ids[i]) for i in part],
                            "photo_ids": [photos[i] for i in part],
                            "min_similarity": min(
                                score(i, j) for i, j in combinations(sorted(part), 2)
                            ),
                        }
                    )
            groups.sort(key=lambda g: g["min_similarity"])
            count = sum(len(g["local_face_ids"]) for g in groups)
            trials.append({"floor": floor, "face_count": count, "groups": groups})
            LOG.info(
                "Preview only space=%s recovery_floor=%s groups=%d faces=%d",
                space,
                floor,
                len(groups),
                count,
            )
        plan["recovered_review_groups"] = trials


def _crop(root, fid):
    for suffix in ("_ctx.jpg", ".jpg"):
        path = root / f"{fid % 256:02x}" / f"{fid}{suffix}"
        try:
            with Image.open(path, formats=["JPEG"]) as image:
                image.thumbnail((220, 220))
                buf = BytesIO()
                image.convert("RGB").save(buf, "JPEG", quality=88)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return None


_HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>Better Faces · Recovered groups</title>
<style>
body{margin:auto;max-width:1120px;padding:24px;background:#f2f5f4;color:#193436;font:16px/1.5 system-ui}
header{background:#123d3b;color:white;padding:24px;border-radius:14px}
h1,h3,p,figure{margin:0} header small{color:#92e6c6;letter-spacing:2px}
nav,section{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
a{color:#00685b;font-weight:600} nav a,article{background:white;border-radius:12px;padding:16px}
article{margin:14px 0;border:1px solid #dae5e1} article p,figcaption{color:#466665;font-size:14px}
figure{width:154px} img,span{display:grid;place-items:center;background:#edf2f2;width:100%;height:154px;object-fit:contain;border-radius:8px}
figcaption{padding:5px 0} h2{margin-top:32px}
</style><header id="top"><small>BETTER FACES · PREVIEW ONLY</small>
<h1>Recovered groups</h1>"""


def _render(out, root, space, trials):
    out.write(_HEADER)
    out.write(f"<p>{datetime.now(UTC):%Y-%m-%d %H:%M UTC}</p>")
    out.write(
        f"<p>{escape(space)} · Each threshold is a separate alternative. Faces may repeat across alternatives.</p></header><nav>"
    )
    for index, trial in enumerate(trials):
        out.write(
            f'<a href="#t{index}">Floor {trial["floor"]} · {len(trial["groups"])} groups · {trial["face_count"]} faces</a>'
        )
    out.write(
        "</nav><p>Groups appear in order of increasing minimum pairwise similarity across all models.</p>"
    )
    for index, trial in enumerate(trials):
        out.write(f'<h2 id="t{index}">Similarity floor {trial["floor"]}</h2>')
        if not trial["groups"]:
            out.write("<p>No groups met this threshold.</p>")
        for number, group in enumerate(trial["groups"], 1):
            ids = group["local_face_ids"]
            reason = escape(group["reason"].replace("_", " "))
            out.write(
                f"<article><h3>Group {number} · {len(ids)} faces · Minimum {group['min_similarity']:.4f}</h3>"
            )
            out.write(
                f"<p>Source cluster {group['cluster_id']} · Rejected for {reason}</p><section>"
            )
            for fid, photo in zip(ids, group["photo_ids"], strict=True):
                figure(out, root, fid, photo)
            out.write('</section><a href="#top">Thresholds ↑</a></article>')
    out.write("</html>")


def figure(out, root, fid, photo, caption=""):
    if caption:
        caption = " · " + caption
    crop = _crop(root, fid)
    out.write("<figure>")
    out.write(
        f'<img loading="lazy" alt="Face {fid}" src="data:image/jpeg;base64,{crop}">'
        if crop
        else "<span>Crop unavailable</span>"
    )
    out.write(
        f"<figcaption>Face {fid} · Photo {photo}{escape(caption)}</figcaption></figure>"
    )


def write_html(path, root, space, trials):
    write_private(path, _render, root, space, trials)


def write_private(path, render, *args):
    # Embedded crops make this a private account artifact.
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as out:
        tmp = Path(out.name)
        try:
            render(out, *args)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
