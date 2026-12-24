"""Private, offline contact sheets for headless preview decisions."""

import base64
import json
import logging
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

LOG = logging.getLogger(__name__)


def _crop(root, fid):
    for suffix in ("_ctx", ""):
        path = root / f"{fid % 256:02x}" / f"{fid}{suffix}.jpg"
        try:
            if not path.resolve().is_relative_to(root):
                continue
            with Image.open(path) as image:
                image.thumbnail((160, 160))
                buf = BytesIO()
                image.convert("RGB").save(buf, "JPEG", quality=78)
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return None


def _group(entry):
    target = entry.get("target") or {}
    if entry["mode"] == "auto_assign":
        return f"Person {target.get('person_id')}"
    if target.get("group_id"):
        return f"Existing {target['group_id']}"
    return f"Review {target.get('seed_review_id', entry.get('review_id'))}"


def export(settings, plans, fresh):
    clusters = {
        int(fresh.face_ids[pos]): info
        for info in fresh.clusters.values()
        for pos in info.members
    }
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    start, end = template.split("/*ROWS*/")
    root = settings.storage.crops_dir.resolve()
    for space, plan in plans.items():
        dest = settings.storage.data_dir / f"spbf-preview-{space}.html"
        path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=dest.parent, delete=False
            ) as temp:
                path = Path(temp.name)
                temp.write(start)
                for entry in plan["faces"]:
                    fid = entry.get("local_face_id")
                    info = clusters.get(fid)
                    row = {
                        "face": fid,
                        "photo": entry.get("photo_id"),
                        "group": _group(entry),
                        "mode": entry["mode"],
                        "reason": entry.get("reason"),
                        "outcome": entry["outcome"],
                        "score": entry.get("confidence"),
                        "cluster": int(info.cluster_id) if info else None,
                        "size": len(info.members) if info else None,
                        "votes": info.labeled_total if info else None,
                        "cohesion": float(info.cohesion)
                        if info and info.cohesion is not None
                        else None,
                        "image": _crop(root, fid) if fid is not None else None,
                    }
                    temp.write(
                        json.dumps(row, allow_nan=False).replace("<", "\\u003c") + ",\n"
                    )
                temp.write(end)
            path.replace(dest)
            LOG.info("Wrote private crop gallery to %s", dest)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
