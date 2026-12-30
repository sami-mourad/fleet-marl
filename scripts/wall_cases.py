"""Held-out, single-refuge aisles for the wall action comparison. No policy inputs here."""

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
    bend: int
    mouth: int
    gap: int


# Count cells along the route from B's goal to A's goal, starting at zero.
# The bend adds cells perpendicular to the straight segment at its far end.
AISLES = (
    Aisle("short_mouth", 8, 0, 3, 1),
    Aisle("short_back", 8, 0, 2, 1),
    Aisle("turn_mouth", 8, 1, 3, 2),
    Aisle("turn_meet", 9, 1, 4, 2),
    Aisle("far_mouth", 8, 2, 3, 3),
    Aisle("far_meet", 9, 2, 4, 4),
    Aisle("far_back", 8, 3, 2, 4),
    Aisle("far_bend", 9, 3, 5, 5),
)
FAMILIES = tuple(a.family for a in AISLES)


def _case(a, mirror, turns):
    def point(row, col):
        if mirror:
            col = 8 - col
        for _ in range(turns):
            row, col = col, 8 - row
        return row, col

    path = [point(4, x) for x in range(a.straight)]
    path.extend(point(4 + d, a.straight - 1) for d in range(1, a.bend + 1))
    i, j, k = 3, 3 + a.gap, a.mouth
    pocket = point(3, k)
    starts = (path[i], path[j], path[2], path[-3])
    goals = (path[-1], path[0], path[1], path[-2])

    # Helpers clear on tick 1. A approaches and waits inside until B clears the mouth.
    step = 1 if i < k else -1
    approach = [path[t] for t in range(i + step, k + step, step)]
    enter = [path[i], *approach, pocket]
    routes = (
        [*enter, *([pocket] * (j - k + 1)), *path[k:]],
        [*([path[j]] * len(enter)), *reversed(path[:j])],
        [goals[2]],
        [goals[3]],
    )
    moves = {tuple(delta): index for index, delta in enumerate(conflicts.MOVES.tolist())}

    def commands(start, route):
        return [moves[r - x, c - y] for (x, y), (r, c) in pairwise([start, *route])]

    tracks = [commands(p, r) for p, r in zip(starts, routes, strict=True)]
    return conflicts.Case(
        f"wall-{a.family}-{'mirror-' if mirror else ''}r{90 * turns}",
        a.family,
        frozenset([*path, pocket]),
        starts,
        goals,
        path[k],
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
