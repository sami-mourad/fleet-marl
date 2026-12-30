"""Opt-in high-level HFO observations indexed by an offensive client's fixed roster."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

INVALID = -2.0
PREFIX = 10
SUFFIX = 2
PlayerKey = tuple[str, int]


@dataclass(frozen=True)
class RosterView:
    raw: tuple[float, ...]
    canonical: tuple[float, ...]
    keys: tuple[PlayerKey, ...]
    raw_ids: tuple[int | None, ...]
    ids: tuple[int | None, ...]
    source_slots: tuple[int | None, ...]
    visible: tuple[bool, ...]
    valid: tuple[bool, ...]


def _roster(side: str, numbers: Sequence[int]) -> tuple[PlayerKey, ...]:
    ordered = hasattr(numbers, "__getitem__") and not isinstance(numbers, (str, bytes, dict))
    if not ordered:
        raise ValueError("roster must have a fixed order")
    keys = []
    for n in numbers:
        if isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 11:
            raise ValueError(f"invalid uniform number {n!r}")
        keys.append((side, int(n)))
    if len(set(keys)) != len(keys) or len(keys) > (10 if side == "l" else 11):
        raise ValueError(f"duplicate or oversized roster for side {side}")
    return tuple(keys)


def _feature(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"invalid HFO feature {value!r}")
    return float(value)


def _indices(slot: int, teammates: int) -> tuple[int, ...]:
    # Three contiguous teammate channels, then all (x, y, uniform number) triples.
    channels = tuple(PREFIX + group * teammates + slot for group in range(3))
    start = PREFIX + 3 * teammates + 3 * slot
    return (*(channels if slot < teammates else ()), start, start + 1, start + 2)


def roster_view(
    state: Sequence[float], teammates: Sequence[int], opponents: Sequence[int] = ()
) -> RosterView:
    """Map a single high-level observation by side and reported uniform number.

    Pass the fixed offensive roster excluding self, then the defensive roster.
    Absent players retain their assigned slots with all features marked invalid.
    No world state, nearest-neighbor guess or previous observation enters this view.
    """
    left = _roster("l", teammates)
    keys = left + _roster("r", opponents)
    raw = tuple(_feature(v) for v in state)
    expected = PREFIX + 3 * len(left) + 3 * len(keys) + SUFFIX
    if len(raw) != expected:
        raise ValueError(f"expected {expected} high-level features, received {len(raw)}")

    fields = [_indices(i, len(left)) for i in range(len(keys))]
    destinations = {key: i for i, key in enumerate(keys)}
    canonical = [*raw[:PREFIX], *([INVALID] * (expected - PREFIX - SUFFIX)), *raw[-SUFFIX:]]
    raw_ids: list[int | None] = [None] * len(keys)
    ids: list[int | None] = [None] * len(keys)
    slots: list[int | None] = [None] * len(keys)
    for rank, indices in enumerate(fields):
        number = raw[indices[-1]]
        if number == INVALID:
            if any(raw[i] != INVALID for i in indices):
                raise ValueError(f"features without identity at slot {rank}")
            continue
        side = "l" if rank < len(left) else "r"
        if not number.is_integer() or (side, int(number)) not in destinations:
            raise ValueError(f"unexpected identity {(side, number)}")
        key = side, int(number)
        dest = destinations[key]
        if slots[dest] is not None:
            raise ValueError(f"duplicate identity {key}")
        if INVALID in (raw[indices[-3]], raw[indices[-2]]):
            raise ValueError(f"incomplete coordinates for {key}")
        slots[dest] = rank
        ids[dest] = raw_ids[rank] = key[1]
        for src, dst in zip(indices, fields[dest], strict=True):
            canonical[dst] = raw[src]

    return RosterView(
        raw=raw,
        canonical=tuple(canonical),
        keys=keys,
        raw_ids=tuple(raw_ids),
        ids=tuple(ids),
        source_slots=tuple(slots),
        visible=tuple(i is not None for i in ids),
        valid=tuple(v != INVALID for v in canonical),
    )
