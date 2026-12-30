"""Static support, actor observations and action timing are different quantities."""

from collections import Counter

import numpy as np
import pytest

from fleetbench.collector import collect_batch
from fleetbench.world import layout
from scripts import bay_exposure as exposure
from scripts import conflicts


@pytest.fixture(scope="module")
def views():
    return exposure.templates()


def test_all_pocket_symmetries_are_detected_from_real_actor_views(views):
    assert len(views) == 8
    for case in conflicts.fixtures():
        if case.family != "pocket":
            continue
        a, b = views[case.id]
        for view in (a, b):
            far = np.argwhere(view[2])[0]
            assert view[1][tuple(far)] == 1
            assert abs(far - 2).sum() == 2
        h = exposure.direction((np.argwhere(a[2])[0] - 2) // 2)
        pose = exposure.pose(a[0], h)
        assert pose["refuge"] and pose["sides"] == [case.witness[0][0]]
        assert exposure.relative(case.witness[0][0], h, pose["sides"]) == "side_open"
        board = np.ones((9, 9), dtype=int)
        for cell in case.free:
            board[cell] = 0
        counts, poses = exposure.geometry(board, views)
        assert len(poses) == counts["poses"] == 40
        assert counts["wall_A"] == counts["refuge"] == 2
        assert counts["wall_B"] == 1


def test_default_map_has_real_junctions_but_no_one_cell_refuge(views):
    counts, poses = exposure.geometry(layout(exposure.TASK, "train"), views)
    assert len({(*p["xy"], p["heading"]) for p in poses}) == 63 * 4
    assert counts["junction"] > 0
    assert counts["wall_A"] == counts["wall_B"] == counts["refuge"] == 0


def test_first_block_is_eligible_at_issue_and_excluded_from_strict_prefix(views):
    # Slot 3 sees a neighbor two cells north and has a free exit on its right.
    # Wait, issue a blocked move into the left wall, then take the free exit.
    actions = np.zeros((1, 24, 4), dtype=np.uint8)
    actions[0, :3, 3] = [0, 3, 4]
    rows, _ = collect_batch(exposure.TASK, None, [(0, 1266824012, 0)], 0, recorded=actions)
    _, events = exposure.contacts(rows, views, 16, Counter({0: 5}))
    focal = [e for e in events if e["agent"] == 3]
    assert [e["tick"] for e in focal] == [0, 1, 2]
    assert [e["prior"] for e in focal] == [0, 0, 1]
    assert [e["blocked"] for e in focal] == [False, True, False]
    table = exposure.tally(focal)
    row = table["junction"]
    assert row["episodes"] == row["reset"] == row["strict_before"] == 1
    assert row["n"] == 3 and row["sampled_copies"] == 15
    assert row["strict_actions"] == {"wait": 1}
    assert row["no_prior_actions"] == {"wait": 1, "side_closed": 1}
    assert row["all_actions"]["side_open"] == 1
    assert table["opposed"]["n"] == table["refuge"]["n"] == 0
    # A peer blocking on the very same tick changes only the pair-strict result.
    one = exposure.tally([dict(focal[0], peer_blocked=True)])["junction"]
    assert one["strict_before"] == one["pair_no_prior"] == 1
    assert one["pair_strict_before"] == 0 and one["pair_strict_actions"] == {}
    rows["obs"][0, 0, 3, 0] = 1 - rows["obs"][0, 0, 3, 0]
    with pytest.raises(ValueError, match="geometry"):
        exposure.contacts(rows, views, 16, Counter())
