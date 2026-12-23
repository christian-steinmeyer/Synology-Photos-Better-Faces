import json
from unittest.mock import Mock

import pytest

from spbf import headless
from spbf.face_snapshot import snapshot


def face(fid):
    return {
        "face_id": fid,
        "person_id": 7,
        "name": "Private",
        "face_bounding_box": {
            "top_left": {"x": 0.1, "y": 0.2},
            "bottom_right": {"x": 0.4, "y": 0.6},
        },
    }


def client_with(faces):
    client = Mock()
    client.call.side_effect = [
        {"list": [{"id": 7, "name": "Private"}]},
        {"list": [{"id": 10, "filename": "Private"}]},
        {"list": faces},
    ]
    return client


def test_snapshot_is_ordered_and_read_only():
    client = client_with([face(4), face(2)])
    rows = snapshot(client, "test", "shared", 7, [10, 10])
    assert [call.args[1] for call in client.call.call_args_list] == [
        "get",
        "get",
        "list_face",
    ]
    assert "Private" not in json.dumps(rows)
    assert rows[0]["space"] == "shared"
    assert rows[2] == {
        "syno_face_id": 2,
        "photo_id": 10,
        "person_id": 7,
        "bbox": (0.1, 0.2, 0.4, 0.6),
    }
    assert rows[3]["syno_face_id"] == 4
    assert snapshot(client_with([]), "test", "shared", 7, [10]) == rows[:2]


@pytest.mark.parametrize("faces", [[face(1), face(1)], [face(0)]])
def test_bad_ids(faces):
    with pytest.raises(ValueError, match="invalid face"):
        snapshot(client_with(faces), "test", "personal", 7, [10])


def test_reject_unconfigured_space(monkeypatch, tmp_path):
    monkeypatch.setenv("SPBF_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SYNOLOGY_URL", "https://nas.invalid")
    monkeypatch.setenv("PASS_TEST", "secret")
    monkeypatch.setattr(
        headless,
        "load_accounts",
        lambda: [
            {
                "id": "test",
                "username": "user",
                "password_env": "PASS_TEST",
                "spaces": ["personal"],
            }
        ],
    )
    with pytest.raises(SystemExit) as exc:
        headless.main(["face-snapshot", "test", "shared", "7", "10"])
    assert exc.value.code == 2


def test_missing_list_is_not_an_empty_photo():
    with pytest.raises(TypeError, match="Missing face list"):
        snapshot(client_with(None), "test", "personal", 7, [10])
