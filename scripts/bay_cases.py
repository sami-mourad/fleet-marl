"""Locked passing-bay geometries. No policy inference is used to construct the cases."""

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.conflicts import MOVES, Case, _summary, replay


@dataclass(frozen=True)
class Placement:
    family: str
    row: int
    bay_column: int
    starts: tuple[int, int, int, int]
    helper_goals: tuple[int, int]


# All four starts and goals lie on one aisle. The bay has a single entrance.
PLACEMENTS = (
    Placement("gap1_back", 4, 2, (3, 4, 2, 6), (1, 7)),
    Placement("gap2_center", 4, 4, (3, 5, 2, 7), (1, 6)),
    Placement("gap3_back", 4, 1, (2, 5, 3, 6), (4, 7)),
    Placement("gap4_side", 3, 3, (1, 5, 2, 6), (3, 7)),
    Placement("gap6_center", 3, 4, (1, 7, 3, 6), (2, 5)),
)
FAMILIES = tuple(p.family for p in PLACEMENTS)


def _case(p, turns, mirror):
    def orient(row, col):
        if mirror:
            col = 8 - col
        for _ in range(turns):
            row, col = col, 8 - row
        return row, col

    def aisle(col):
        return orient(p.row, col)

    left, right = p.starts[:2]
    bay = p.bay_column
    pocket = orient(p.row - 1, bay)
    junction = aisle(bay)
    helper_c, helper_d = map(aisle, p.helper_goals)
    goals = (aisle(8), aisle(0), helper_c, helper_d)
    starts = tuple(map(aisle, p.starts))

    # One sufficient schedule. Clear both helpers, park A, pass B, release A.
    # Each path ends on arrival. Retired agents receive no-op commands thereafter.
    direction = 1 if left < bay else -1
    enter = [aisle(x) for x in range(left + direction, bay + direction, direction)]
    paths = (
        [
            aisle(left),
            *enter,
            pocket,
            *([pocket] * right),
            junction,
            *[aisle(x) for x in range(bay + 1, 9)],
        ],
        [aisle(right)] * (len(enter) + 2) + [aisle(x) for x in range(right - 1, -1, -1)],
        [helper_c],
        [helper_d],
    )
    current = list(starts)
    commands = []
    for t in range(max(map(len, paths))):
        joint = []
        for i, path in enumerate(paths):
            target = path[t] if t < len(path) else current[i]
            delta = [target[0] - current[i][0], target[1] - current[i][1]]
            joint.append(MOVES.tolist().index(delta))
            current[i] = target
        commands.append(tuple(joint))
    return Case(
        f"bay-{p.family}-{'mirror-' if mirror else ''}r{turns * 90}",
        p.family,
        frozenset([pocket, *map(aisle, range(9))]),
        starts,
        goals,
        junction,
        pocket,
        tuple(commands),
    )


def fixtures():
    """Five assignments, each reflected or unchanged and rotated four ways."""
    return tuple(_case(p, t, m) for p in PLACEMENTS for m in (False, True) for t in range(4))


def fingerprint():
    """Canonical hash of the ordered geometries, assignments and feasibility tapes."""
    data = [{**asdict(c), "free": sorted(c.free)} for c in fixtures()]
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def witnesses():
    rows = []
    for case in fixtures():
        result = replay(case, case.witness)
        if (
            not result["team_success"]
            or result["blocked"]
            or not result["pair_detour"]
            or not result["pocket_used"]
        ):
            raise ValueError(f"failed bay witness for {case.id}")
        rows.append(result)
    return {
        "summary": _summary(rows),
        "by_family": {f: _summary([r for r in rows if r["family"] == f]) for f in FAMILIES},
        "cases": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps({"kind": "feasibility tapes", "sha256": fingerprint(), **witnesses()}, indent=2)
    )
