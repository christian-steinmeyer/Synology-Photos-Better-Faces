import numpy as np

from spbf import group_preview, native_review


def test_recovery_requires_all_models_and_unclaimed_faces(db_helpers):
    h = db_helpers
    for fid in (1, 2, 3, 4):
        h.insert_photo("personal", fid)
        h.insert_face("personal", fid, 100, 100, 200, 200)
        h.insert_embedding(fid, "arcface", [1, 0])
        if fid != 4:
            h.insert_embedding(fid, "other", [0, 1] if fid == 3 else [1, 0])
    ids = [4, 2, 3, 1]
    indices = np.tile(np.arange(4), (4, 1))
    data = ids, None, indices, np.ones_like(indices)
    meta = {i: {"photo_id": i} for i in ids}
    source = {
        "local_face_ids": ids,
        "cluster_id": 1,
        "reason": "incompatible_embeddings",
    }
    plan = {"blocked_review_groups": [source]}

    def recover(claimed, minimum=2):
        policy = native_review.Policy(review_min_photos=minimum)
        group_preview.populate(h.conn, {"personal": plan}, data, meta, policy, claimed)
        return plan["recovered_review_groups"][0]["groups"]

    (group,) = recover(set())
    assert sorted(group["local_face_ids"]) == [1, 2]
    assert not recover({1})
    assert not recover(set(), minimum=3)
