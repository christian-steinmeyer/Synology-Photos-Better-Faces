"""Per-account similarity floors for new detections only."""

import math


def validate(floors):
    if not isinstance(floors, dict):
        raise ValueError("assignment_floors must be an object")
    for key, value in floors.items():
        parts = key.split(":")
        if (len(parts) != 3 or parts[0] not in ("personal", "shared")
                or parts[1] not in ("cluster", "nearest") or not parts[2].strip()
                or type(value) not in (float, int) or not 0 <= value <= 1):
            raise ValueError(f"Invalid assignment_floors entry {key!r}")
    return floors


def prediction(payload, score, floors):
    route = "nearest" if "nearest_person" in payload else "cluster"
    detector = payload.get("detector")
    key = f"{payload.get('space')}:{route}:{detector}"
    floor = floors.get(key) if detector else None
    if floor is None:
        reason = "unvalidated_route"
    elif score is None or not math.isfinite(score) or score < floor:
        reason = "below_floor"
    else:
        reason = "meets_floor"
    return dict(route=route, detector=detector, floor=floor, reason=reason,
                auto_assign_eligible=reason == "meets_floor")
