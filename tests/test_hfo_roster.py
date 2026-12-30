"""Regression coverage for grouped high-level HFO observations on offense."""

import json
from itertools import permutations
from math import hypot
from pathlib import Path

import numpy as np
import pytest

from scripts.hfo_roster import INVALID, roster_view

BASIC = (0.2, -0.3, 0.4, -0.2, 0.3, -1, 0.2, 0.6, 0.8, 0.1)
TAIL = (-1, 0.8)
LEFT = {7: (0.1, 0.2, 0.3, 0.4, 0.5, 7), 11: (-0.1, -0.2, -0.3, -0.4, -0.5, 11)}
RIGHT = {7: (0.3, -0.9, 7), 9: (0, -0.1, 9)}
BLANK = (INVALID,) * 6


def frame(mates, foes):
    angles = tuple(v for group in zip(*(m[:3] for m in mates), strict=True) for v in group)
    players = tuple(v for m in [*mates, *foes] for v in m[-3:])
    return (*BASIC, *angles, *players, *TAIL)


def test_nearest_changes_do_not_exchange_player_histories():
    previous = frame([LEFT[7], LEFT[11]], [RIGHT[7], RIGHT[9]])
    # New frame, teammate 11 has moved closer and is listed first.
    moved = (0.4, -0.7, 0.2, 0.2, -0.2, 11)
    current = frame([moved, LEFT[7]], [RIGHT[9], RIGHT[7]])
    old = roster_view(previous, [7, 11], [7, 9])
    new = roster_view(current, [7, 11], [7, 9])
    assert old.raw_ids[0] == 7 and new.raw_ids[0] == 11
    assert old.ids == new.ids == (7, 11, 7, 9)
    assert new.keys == (("l", 7), ("l", 11), ("r", 7), ("r", 9))
    assert new.source_slots == (1, 0, 3, 2)
    assert new.visible == (True,) * 4 and all(new.valid)
    assert new.raw == current
    assert new.canonical == frame([LEFT[7], moved], [RIGHT[7], RIGHT[9]])


def test_ties_and_arbitrary_permutations_preserve_identity_and_all_attributes():
    # Swap players even when distances tie. The supplied roster is intentionally unsorted.
    third = (*LEFT[7][:-1], 3)
    for mates in permutations([third, LEFT[7], LEFT[11]]):
        for foes in permutations(RIGHT.values()):
            src = frame(mates, foes)
            result = roster_view(src, [11, 3, 7], [9, 7])
            assert result.raw == src
            assert result.canonical == frame([LEFT[11], third, LEFT[7]], [RIGHT[9], RIGHT[7]])
            assert roster_view(result.canonical, [11, 3, 7], [9, 7]).canonical == result.canonical


def test_invisible_teammate_leaves_a_hole_and_does_not_shift_the_other():
    data = frame([LEFT[11], BLANK], [BLANK[-3:]])
    view = roster_view(data, [7, 11], [7])
    assert view.keys == (("l", 7), ("l", 11), ("r", 7))
    assert view.raw_ids == (11, None, None)
    assert view.ids == (None, 11, None)
    assert view.source_slots == (None, 0, None)
    assert view.visible == (False, True, False)
    assert view.canonical == frame([BLANK, LEFT[11]], [BLANK[-3:]])
    assert [i for i, v in enumerate(view.valid) if not v] == [10, 12, 14, 16, 17, 18, 22, 23, 24]


def test_no_opponents_and_source_buffer_reuse():
    # Missing closest-opponent distances do not make the teammates invisible.
    vec = np.array(
        [
            *BASIC[:-1],
            INVALID,
            0.5,
            0.1,
            INVALID,
            INVALID,
            0.3,
            -0.4,
            0.1,
            0.2,
            11,
            0.3,
            0.4,
            7,
            *TAIL,
        ],
        dtype=np.float32,
    )
    before = vec.copy()
    view = roster_view(vec, (7, 11))
    assert np.array_equal(vec, before)
    vec.fill(0)
    assert view.raw == tuple(before)
    assert view.canonical == tuple(
        before[[*range(10), 11, 10, 13, 12, 15, 14, 19, 20, 21, 16, 17, 18, 22, 23]]
    )
    assert view.visible == (True, True)
    assert [i for i, v in enumerate(view.valid) if not v] == [9, 12, 13]


def test_no_other_players():
    data = (*BASIC[:-1], INVALID, *TAIL)
    result = roster_view(data, [])
    assert result.canonical == result.raw == data
    assert result.keys == result.ids == result.visible == result.source_slots == ()


@pytest.mark.parametrize("invalid", [0, 12, -1, 1.25, 7.001, float("nan"), float("inf"), True, "7"])
def test_malformed_or_unexpected_uniform_number(invalid):
    with pytest.raises(ValueError):
        roster_view(frame([(*LEFT[7][:-1], invalid)], []), [7])


def test_no_inferred_identity_from_partial_data():
    with pytest.raises(ValueError, match="without identity"):
        roster_view(frame([(*LEFT[7][:-1], INVALID)], []), [7])
    with pytest.raises(ValueError, match="incomplete"):
        roster_view(frame([], [(INVALID, 0, 7)]), [], [7])
    with pytest.raises(ValueError, match="unexpected"):
        roster_view(frame([LEFT[7]], [RIGHT[9]]), [7], [7])


def test_duplicate_and_invalid_rosters():
    with pytest.raises(ValueError, match="duplicate identity"):
        roster_view(frame([LEFT[7], LEFT[7]], []), [7, 11])
    with pytest.raises(ValueError, match="duplicate identity"):
        roster_view(frame([], [RIGHT[7], RIGHT[7]]), [], [7, 9])
    for wrong in [[True], [12], [7, 7], {7, 11}, list(range(1, 12)), [7.0]]:
        with pytest.raises(ValueError):
            roster_view(frame([BLANK] * len(wrong), []), wrong)
    with pytest.raises(ValueError, match="high-level"):
        roster_view(frame([], []), [7])


def test_live_observer_seven_keeps_teammates_when_distance_rank_changes():
    fixture = Path(__file__).resolve().parents[1] / "controls/hfo/identity-example.json"
    frames = json.loads(fixture.read_text())
    assert [(r["unum"], r["cycle"]) for r in frames] == [(7, 18), (7, 19)]
    before, after = (roster_view(r["obs"], [8, 11]) for r in frames)
    assert before.raw_ids == (11, 8) and after.raw_ids == (8, 11)
    assert before.source_slots == (1, 0) and after.source_slots == (0, 1)
    assert before.ids == after.ids == (8, 11)
    # Independently permute every per-teammate field of the high-level feature set.
    indices = [*range(10), 11, 10, 13, 12, 15, 14, 19, 20, 21, 16, 17, 18, 22, 23]
    assert before.canonical == tuple(frames[0]["obs"][i] for i in indices)
    assert after.canonical == tuple(frames[1]["obs"])
    assert before.visible == after.visible == (True, True)

    def meters(a, b):
        # HFO uses [-1,1] for a 63 m offensive x span and a 74.8 m y span.
        return hypot(31.5 * (a[0] - b[0]), 37.4 * (a[1] - b[1]))

    # Both players remain present. Their measured distance ordering reverses.
    x, y = before.canonical, after.canonical
    assert meters(x, x[16:]) > meters(x, x[19:])
    assert meters(y, y[16:]) < meters(y, y[19:])
    # A one-step position history keyed on slot zero would assign 11's state to 8.
    assert meters(before.raw[16:], after.raw[16:]) == pytest.approx(20.6114, abs=1e-4)
    assert meters(x[16:], y[16:]) == 0
    assert meters(x[19:], y[19:]) == pytest.approx(1.0, abs=1e-4)
