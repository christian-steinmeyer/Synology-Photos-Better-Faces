"""Read-only, deterministic snapshots of live Synology annotations."""

import argparse
import json
from contextlib import closing

from synopticon.config import load_settings
from synopticon.db import store
from synopticon.syno import foto
from synopticon.syno.client import SynoClient
from synopticon.syno.models import SynoFace

from .native_review import _clip_bbox


def _person(client, space, person_id):
    person = foto.get_person(client, space, person_id)
    if (person.space, person.id) != (space, person_id):
        raise ValueError("Unexpected person returned")
    return person


def snapshot(client, account, space, person_id, photo_ids, *, target_id=None):
    people = [_person(client, space, person_id)]
    if target_id is not None:
        if target_id == person_id:
            raise ValueError("Source and target must differ")
        target = _person(client, space, target_id)
        if not (target.name or "").strip():
            raise ValueError("Target is no longer named")
        people.append(target)
    rows = []
    for person in people:
        row = {
            "account": account,
            "space": space,
            "person_id": person.id,
            "item_count": person.item_count,
            "named": bool(person.name),
            "show": person.show,
        }
        if target_id is not None:
            row["role"] = "source" if person.id == person_id else "target"
        rows.append(row)
    for photo_id in sorted(set(photo_ids)):
        item = foto.get_item(client, space, photo_id)
        if (item.space, item.id) != (space, photo_id):
            raise ValueError("Unexpected photo returned")
        rows.append({"photo_id": photo_id, "filesize": item.filesize})
        # The upstream convenience reader treats a missing list as an empty photo.
        api = client.api_name(space, "Browse.Item")
        data = client.call(
            api,
            "list_face",
            version=client.version_for(api, 7),
            id_item=photo_id,
            additional=["thumbnail"],
        )
        if not isinstance(data.get("list"), list):
            raise TypeError("Missing face list")
        faces = [SynoFace.from_api(space, photo_id, raw) for raw in data["list"]]
        seen = set()
        for face in sorted(faces, key=lambda f: f.face_id):
            box = face.bbox.as_tuple()
            if (
                (face.space, face.photo_id) != (space, photo_id)
                or face.face_id <= 0
                or face.face_id in seen
                or _clip_bbox(box) != box
            ):
                raise ValueError("Ambiguous or invalid face annotation")
            seen.add(face.face_id)
            rows.append(
                {
                    "photo_id": photo_id,
                    "syno_face_id": face.face_id,
                    "person_id": face.person_id,
                    "bbox": box,
                }
            )
    if target_id is not None:
        for person in people:
            photos = {
                r["photo_id"]
                for r in rows
                if "syno_face_id" in r and r["person_id"] == person.id
            }
            if not photos or len(photos) != person.item_count:
                raise ValueError(f"Incomplete photo coverage for person {person.id}")
            current = _person(client, space, person.id)
            if (current.name, current.show, current.item_count) != (
                person.name,
                person.show,
                person.item_count,
            ):
                raise ValueError("Group changed during snapshot")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("account")
    parser.add_argument("space", choices=["personal", "shared"])
    parser.add_argument("person_id", type=int)
    parser.add_argument("photo_ids", nargs="+", type=int)
    parser.add_argument("--target-person-id", type=int)
    args = parser.parse_args()
    settings = load_settings()
    with closing(store.connect(settings)) as conn, SynoClient(settings, conn) as client:
        rows = snapshot(
            client,
            args.account,
            args.space,
            args.person_id,
            args.photo_ids,
            target_id=args.target_person_id,
        )
    print("\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in rows))
