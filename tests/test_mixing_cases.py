"""Check the locked mixer comparison holdout without loading a trained policy."""

from collections import Counter, deque
from itertools import product

import numpy as np
import torch

from fleetbench.world import layout
from scripts import bay_eval, bay_practice, conflicts, mixing_cases, wall_cases, wall_eval

CASES = mixing_cases.fixtures()
PRACTICE = tuple(bay_practice.room(i) for i in range(24))


def _shape(free):
    # Canonicalize under all grid rotations, reflections and translations.
    versions = []
    for axis, sx, sy in product((0, 1), (-1, 1), (-1, 1)):
        points = [(sx * p[axis], sy * p[1 - axis]) for p in free]
        x0 = min(x for x, _ in points)
        y0 = min(y for _, y in points)
        versions.append(tuple(sorted((x - x0, y - y0) for x, y in points)))
    return min(versions)


def test_locked_assignments_and_distinct_board_shapes():
    assert (
        mixing_cases.fingerprint()
        == "1d62075e3d6c0110ac4df0a3bae3ca28f2ab37970a186261c1e41d6f0746e40d"
    )
    assert len(CASES) == len({c.id for c in CASES}) == len({c.free for c in CASES}) == 64
    assert Counter(c.family for c in CASES) == {f: 8 for f in mixing_cases.FAMILIES}
    old = {_shape(c.free) for c in PRACTICE + bay_eval.CASES + wall_cases.fixtures()}
    for split in ("train", "val"):
        old.add(_shape(np.argwhere(layout(conflicts.TASK, split) == 0)))
    shapes = {c.family: _shape(c.free) for c in CASES}
    assert len(set(shapes.values())) == 8
    assert old.isdisjoint(shapes.values())
    for c in CASES:
        assert _shape(c.free) == shapes[c.family]
        assert len(set(c.starts + c.goals)) == 8
        assert set(c.starts + c.goals) <= c.free
        assert all(0 <= r < 9 and 0 <= col < 9 for r, col in c.free)
        gap = _l1(*c.starts[:2])
        assert any(a.family == c.family and a.gap == gap for a in mixing_cases.AISLES)


def _local_resets(cases, agents):
    for c in cases:
        env = conflicts._environment(c)
        try:
            obs, _ = env.reset()
            for local in obs[:agents]:
                # Walls, current occupancy and clipped goal. No pose or case label.
                yield tuple(np.asarray(local).ravel())
        finally:
            env.close()


def test_focal_resets_do_not_copy_any_robot_reset_in_bay_practice():
    assert set(_local_resets(PRACTICE, 4)).isdisjoint(_local_resets(CASES, 2))


def _l1(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def test_unique_bay_and_axis_distance_accounting_even_past_the_turn():
    for c in CASES:
        edges = {x: {y for y in c.free if _l1(x, y) == 1} for x in c.free}
        assert edges[c.pocket] == {c.junction}
        assert {x for x, near in edges.items() if len(near) >= 3} == {c.junction}
        assert {x for x, near in edges.items() if len(near) == 1} == {*c.goals[:2], c.pocket}
        for goal in c.goals:
            distance = {goal: 0}
            todo = deque([goal])
            while todo:
                x = todo.popleft()
                for y in edges[x] - distance.keys():
                    distance[y] = distance[x] + 1
                    todo.append(y)
            assert distance == {x: _l1(x, goal) for x in c.free}


def _first_inversions(c, close):
    # Remove both helpers and the horizon. A failed command can be represented by
    # a wait. Under block_both nobody can move into a cell occupied at tick start.
    free = c.free - {c.pocket} if close else c.free
    starts = c.starts[:2]
    axis = 0 if starts[0][0] != starts[1][0] else 1
    assert starts[0][1 - axis] == starts[1][1 - axis]
    sign = starts[1][axis] - starts[0][axis]
    queue, seen = deque([starts]), {starts}
    while queue:
        a, b = queue.popleft()
        # Before the first inversion the pair cannot even retire a single member.
        assert a != c.goals[0] and b != c.goals[1]
        choices_a = [n for n in free if n != b and _l1(a, n) <= 1]
        choices_b = [n for n in free if n != a and _l1(b, n) <= 1]
        for x, y in product(choices_a, choices_b):
            if x == y:
                continue
            if (y[axis] - x[axis]) * sign < 0:
                yield (a, b), (x, y)
            elif (x, y) not in seen:
                seen.add((x, y))
                queue.append((x, y))


def test_every_first_order_reversal_requires_a_robot_holding_in_the_bay():
    for c in CASES:
        assert not list(_first_inversions(c, close=True))
        swaps = list(_first_inversions(c, close=False))
        assert swaps
        for (a, b), (x, y) in swaps:
            assert (a == x == c.pocket and b == c.junction) or (
                b == y == c.pocket and a == c.junction
            )


def test_witnesses_pass_cleanly_in_the_actual_four_robot_simulator():
    report = mixing_cases.witnesses()
    assert report["summary"]["team_successes"] == 64 and report["summary"]["blocked"] == 0
    for c, trace in zip(CASES, report["cases"], strict=True):
        assert trace["id"] == c.id
        assert max(trace["arrival_ticks"]) == len(c.witness) <= conflicts.TASK.horizon
        assert trace["actions"] == [list(step) for step in c.witness]
        score = bay_eval.score(c, trace)
        assert score["team_clean"] == score["clean"] == score["early_pass_team"] == 1
        assert score["explicit_hold"] == 1 and score["held_with_block"] == 0
        assert score["entry_tick"] < score["pass_tick"] < len(c.witness)
        status = wall_eval.score(c, trace, trace["actions"], "mask")
        assert status["yield_clean"] == status["unaided"] == status["clean_native_hold"] == 1
        plan = next(a for a in mixing_cases.AISLES if a.family == c.family)
        sheltered = 0 if plan.shelter == "A" else 1
        assert tuple(trace["positions"][status["pass_tick"]][sheltered]) == c.pocket


def test_batched_masked_evaluator_accepts_the_same_feasibility_tapes():
    class Witness:
        tick_index = 0

        def tick(self, obs, prev, hidden):
            t = self.tick_index
            self.tick_index += 1
            actions = torch.tensor(
                [c.witness[t] if t < len(c.witness) else (0, 0, 0, 0) for c in CASES]
            )
            return torch.nn.functional.one_hot(actions, 5).float(), torch.zeros_like(prev)

    rows = wall_eval.trials(Witness(), "mask", CASES)
    for c, row in zip(CASES, rows, strict=True):
        assert row["id"] == c.id
        assert row["proposals"] == row["trace"]["actions"] == [list(a) for a in c.witness]
        assert row["stats"]["all_clean_yield"] == 1
        assert row["stats"]["interventions"] == 0
