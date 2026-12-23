"""Read-only, deterministic snapshots of live Synology annotations."""

import json
import sys
from contextlib import closing

from synopticon.config import load_settings
from synopticon.db import store
from synopticon.syno import foto
from synopticon.syno.client import SynoClient
from synopticon.syno.models import SynoFace

from .native_review import _clip_bbox


def snapshot(client, account, space, person_id, photo_ids):
    person = foto.get_person(client, space, person_id)
    if (person.space, person.id) != (space, person_id):
        raise ValueError("Unexpected person returned")
    rows = [
        {
            "account": account,
            "space": space,
            "person_id": person_id,
            "item_count": person.item_count,
            "named": bool(person.name),
            "show": person.show,
        }
    ]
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
    return rows


if __name__ == "__main__":
    account, space, person, *photos = sys.argv[1:]
    settings = load_settings()
    with closing(store.connect(settings)) as conn, SynoClient(settings, conn) as client:
        rows = snapshot(client, account, space, int(person), map(int, photos))
    print("\n".join(json.dumps(row, sort_keys=True, allow_nan=False) for row in rows))
