"""Held-out, single-refuge aisles for the mixer comparison. No policy inputs here."""

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from itertools import pairwise, zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import conflicts


@dataclass(frozen=True)
class Aisle:
    family: str
    straight: int
    down: int
    extension: int
    gap: int
    mouth: int
    shelter: str


# The first segment is horizontal. A turn leads down, followed in some
# cases by another rightward segment. Only the witness specifies who yields.
AISLES = (
    Aisle("near_left", 7, 1, 0, 1, 3, "A"),
    Aisle("near_right", 6, 2, 1, 1, 4, "B"),
    Aisle("step_meet", 7, 1, 1, 2, 4, "A"),
    Aisle("step_back", 8, 1, 1, 2, 2, "A"),
    Aisle("step_right", 7, 3, 2, 3, 5, "B"),
    Aisle("step_left", 8, 2, 1, 3, 3, "A"),
    Aisle("deep_right", 8, 4, 0, 4, 4, "B"),
    Aisle("deep_left", 9, 4, 0, 5, 6, "A"),
)
FAMILIES = tuple(a.family for a in AISLES)


def _case(a, mirror, turns):
    def point(row, col):
        if mirror:
            col = 8 - col
        for _ in range(turns):
            row, col = col, 8 - row
        return row, col

    last = a.straight - 1
    path = [point(4, x) for x in range(a.straight)]
    path.extend(point(4 + d, last) for d in range(1, a.down + 1))
    path.extend(point(4 + a.down, last + x) for x in range(1, a.extension + 1))
    pocket = point(3, a.mouth)
    starts = (path[3], path[3 + a.gap], path[2], path[-3])
    goals = (path[-1], path[0], path[1], path[-2])

    # Plan along a common axis from the passing robot's goal towards the
    # yielding robot's goal. Reverse that axis for B's witness only.
    route = path if a.shelter == "A" else path[::-1]
    yielding, passing = starts[:2] if a.shelter == "A" else starts[1::-1]
    i, j, k = map(route.index, (yielding, passing, path[a.mouth]))
    step = 1 if i < k else -1
    enter = [route[i], *(route[t] for t in range(i + step, k + step, step)), pocket]
    hold = [*enter, *([pocket] * (j - k + 1)), *route[k:]]
    go = [*([route[j]] * len(enter)), *reversed(route[:j])]
    pair = (hold, go) if a.shelter == "A" else (go, hold)
    routes = (*pair, [goals[2]], [goals[3]])
    moves = {tuple(delta): index for index, delta in enumerate(conflicts.MOVES.tolist())}

    def commands(start, route):
        return [moves[r - x, c - y] for (x, y), (r, c) in pairwise([start, *route])]

    tracks = [commands(p, r) for p, r in zip(starts, routes, strict=True)]
    return conflicts.Case(
        f"mix-{a.family}-{'mirror-' if mirror else ''}r{90 * turns}",
        a.family,
        frozenset([*path, pocket]),
        starts,
        goals,
        path[a.mouth],
        pocket,
        tuple(zip_longest(*tracks, fillvalue=0)),
    )


def fixtures():
    """Eight boards, each in the eight orientations of the square."""
    return tuple(_case(a, m, t) for a in AISLES for m in (False, True) for t in range(4))


def fingerprint():
    cases = [{**asdict(c), "free": sorted(c.free)} for c in fixtures()]
    encoded = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def witnesses():
    """Replay privileged solutions independently of the learned actors."""
    rows = []
    for case in fixtures():
        result = conflicts.replay(case, case.witness)
        if (
            not result["team_success"]
            or result["blocked"]
            or not result["pair_detour"]
            or not result["pocket_used"]
        ):
            raise ValueError(f"invalid feasibility tape for {case.id}")
        rows.append(result)
    return {
        "summary": conflicts._summary(rows),
        "by_family": {
            f: conflicts._summary([r for r in rows if r["family"] == f]) for f in FAMILIES
        },
        "cases": rows,
    }


if __name__ == "__main__":
    print(json.dumps({"sha256": fingerprint(), **witnesses()}, indent=2))
