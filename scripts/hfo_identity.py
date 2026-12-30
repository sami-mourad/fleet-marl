"""Compare reported distance rank and roster identity within one HFO session."""

from math import hypot

from scripts.hfo_live import ROSTERS
from scripts.hfo_roster import INVALID, roster_view

# HFO uses separate [-1,1] normalizations for the two axes of its offensive half.
# A 100-micrometre tie tolerance accommodates the float32 coordinate round-trip.
RANK_TOLERANCE_M = 1e-4


def _metres(a, b):
    return hypot((a[0] - b[0]) * 31.5, (a[1] - b[1]) * 37.4)


def _attrs(state, i):
    """Read all six features of a teammate from the two-teammate layout."""
    start = 16 + 3 * i
    return state[10 + i], state[12 + i], state[14 + i], *state[start : start + 3]


def _view(row):
    peers = [u for u in ROSTERS[3] if u != row["unum"]]
    view = roster_view(row["obs"], peers)
    if any(tuple(row[k]) != getattr(view, k) for k in ("raw_ids", "ids", "source_slots")):
        raise ValueError("identity annotation changed")
    # Check the groups separately. Moving just the coordinates and number would
    # preserve IDs yet attach another player's angles to this player's history.
    source = {u: _attrs(view.raw, i) for i, u in enumerate(view.raw_ids) if u is not None}
    for i, u in enumerate(peers):
        if _attrs(view.canonical, i) != source.get(u, (INVALID,) * 6):
            raise ValueError("incorrect teammate feature permutation")
    return view


def _distances(view):
    return [_metres(view.raw, view.raw[start : start + 2]) for start in (16, 19)]


def _inversion(prev, before, row, now):
    return {
        "epoch": row["epoch"],
        "unum": row["unum"],
        "prev_cycle": prev["cycle"],
        "cycle": row["cycle"],
        "prev_raw_ids": list(before.raw_ids),
        "raw_ids": list(now.raw_ids),
        "ids": list(now.ids),
        "prev_distances_m": _distances(before),
        "distances_m": _distances(now),
        "apparent_m": _metres(before.raw[16:18], now.raw[16:18]),
        "player_m": {
            str(u): _metres(before.canonical[start : start + 2], now.canonical[start : start + 2])
            for u, start in zip(now.ids, (16, 19), strict=True)
        },
    }


def analyse(rows):
    """Audit validated step events in logged order, retaining one prior frame per observer.

    Rank disagreements count fully visible in-game frames. Swaps count consecutive
    in-game frame pairs within an epoch with both teammates visible in both frames.
    Distances are in raw slot order. Displacements use the observer's reported positions.
    """
    counts = {
        "eligible": 0,
        "swaps": 0,
        "canonical_swaps": 0,
        "distance_disagreements": 0,
        "visible_frames": 0,
        "distance_ties": 0,
        "invisible_pairs": 0,
        "terminal_pairs": 0,
        "epoch_changes": 0,
        "cycle_gaps": 0,
    }
    swaps = []
    last = {}
    for row in rows:
        if len(row["raw_ids"]) != 2:  # Single client or pair, no relative teammate rank.
            continue
        observer = row["unum"]
        now = _view(row)
        if row["status"] == 0 and all(now.visible):
            d0, d1 = _distances(now)
            counts["visible_frames"] += 1
            counts["distance_disagreements"] += int(d0 > d1 + RANK_TOLERANCE_M)
            counts["distance_ties"] += int(abs(d0 - d1) <= RANK_TOLERANCE_M)
        previous = last.get(observer)
        last[observer] = row, now
        if previous is None:
            continue
        prev, before = previous
        if row["epoch"] != prev["epoch"]:
            counts["epoch_changes"] += 1
        elif prev["status"] or row["status"]:
            counts["terminal_pairs"] += 1
        elif row["cycle"] != prev["cycle"] + 1:
            counts["cycle_gaps"] += 1
        elif not (all(now.visible) and all(before.visible)):
            counts["invisible_pairs"] += 1
        else:
            counts["eligible"] += 1
            counts["canonical_swaps"] += int(before.ids != now.ids)
            if before.raw_ids != now.raw_ids:
                counts["swaps"] += 1
                swaps.append(_inversion(prev, before, row, now))
    return counts, swaps
