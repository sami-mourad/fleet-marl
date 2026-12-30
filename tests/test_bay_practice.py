"""Audit the live practice fork without optimization or an evaluation policy."""

from collections import Counter, deque
from itertools import zip_longest

import numpy as np
import pytest
import torch

from fleetbench.learner import GAMMA
from fleetbench.world import MOVES, layout
from scripts import bay_eval, bay_exposure, bay_policy, conflicts, qmix_probe
from scripts import bay_practice as practice

TASK = bay_policy.TASK
ROOMS = tuple(practice.room(i) for i in range(24))


def test_disjoint_boards_and_assignments_are_fixed_across_seeds():
    excluded = {c.free for c in bay_eval.CASES}
    for split in ("train", "val"):
        excluded.add(frozenset(map(tuple, np.argwhere(layout(TASK, split) == 0))))
    assert len({c.free for c in ROOMS}) == 8
    assert excluded.isdisjoint(c.free for c in ROOMS)
    assert len({(c.free, frozenset(zip(c.starts, c.goals, strict=True))) for c in ROOMS}) == 24
    for case in ROOMS:
        assert len(set(case.starts + case.goals)) == 8
        assert set(case.starts + case.goals) <= case.free
        assert case.witness == ()
    for seed in practice.bay_train.SEEDS:
        specs = qmix_probe.specs(seed, 2415, practice.END - 2400, 15, 4)
        replaced = [s for i, (_, s, _) in enumerate(specs) if i % 4 >= 2]
        assert len(replaced) == 256 and min(replaced) >= 10_000
        assert {practice.template(s) for s in replaced} == set(ROOMS)


def test_disjoint_boards_can_still_repeat_the_original_pocket_sensor():
    original = list(bay_exposure.templates().values())
    matches = Counter()
    for case in ROOMS:
        env = conflicts._environment(case)
        try:
            local, _ = env.reset()
            matches[
                tuple(any(np.array_equal(local[i], x[i]) for x in original) for i in (0, 1))
            ] += 1
        finally:
            env.close()
    assert matches == {(True, False): 8, (False, True): 8, (False, False): 8}


def _schedule(case, spur):
    # Test-only feasibility certificates. Neither is passed to the training collector.
    def move(v):
        return MOVES.tolist().index(v.tolist())

    x, g = np.asarray(case.starts), np.asarray(case.goals)
    heading = (g[0] - g[1]) // 8
    side = np.subtract(case.pocket, case.junction)
    forward, back = move(heading), move(-heading)
    bay, leave = move(side), move(-side)
    distance = int(abs(x[1] - g[1]).sum())
    if spur:
        # B backs past its partner's goal, lets A retire there, then crosses back.
        a = [0] * 6 + [forward] * 5
        b = [0] + [forward] * (8 - distance) + [leave]
        b += [0] * (len(a) - len(b)) + [bay] + [back] * 8
    else:
        a = [bay, 0, 0, leave] + [forward] * 5
        b = [0] * (5 - distance) + [back] * distance
    return tuple(zip_longest(a, b, [move(g[2] - x[2])], [move(g[3] - x[3])], fillvalue=0))


def test_every_exercise_has_two_block_free_solutions_in_pogema():
    for case in ROOMS:
        for spur in (False, True):
            result = conflicts.replay(case, _schedule(case, spur))
            assert result["team_success"] and result["blocked"] == 0
            assert result["pocket_used"] == (not spur)
            assert result["pair_detour"]


def _distances(free, goal):
    d = {goal: 0}
    pending = deque([goal])
    while pending:
        r, c = pending.popleft()
        for dr, dc in MOVES[1:]:
            cell = r + dr, c + dc
            if cell in free and cell not in d:
                d[cell] = d[r, c] + 1
                pending.append(cell)
    assert set(d) == free
    return d


def test_all_free_pairs_are_manhattan_even_when_in_the_extra_spur():
    for free in {case.free for case in ROOMS}:
        for goal in free:
            for pos, d in _distances(free, goal).items():
                assert d == abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


class Idle:
    def __init__(self):
        self.calls = 0

    def tick(self, obs, prev, hidden):
        assert obs.shape == (4, 4, 76)
        self.calls += 1
        return torch.zeros(4, 4, 5), torch.zeros_like(prev)


@pytest.mark.parametrize("radio", [False, True])
def test_live_wave_matches_shelves_and_actor_plus_exploration_only(radio):
    pool = qmix_probe.Replay(TASK, 16, 15, 4)
    specs = pool.expected(0, 4)
    cases = [None, None] + [practice.template(s) for _, s, _ in specs[2:]]
    actor = Idle()
    rows = bay_policy.collect(actor, specs, 0.05, radio, cases=cases)
    assert actor.calls == TASK.horizon  # One fused call per tick, independent of room.
    reference = bay_policy.collect(Idle(), specs, 0.05, radio)
    assert rows[:2].tobytes() == reference[:2].tobytes()
    for row, (eid, seed, _), case in zip(rows, specs, cases, strict=True):
        # Recover every executed command just from the idle actor and keyed RNG.
        rng = np.random.default_rng([seed, eid, 41])
        expected = np.zeros_like(row["action"])
        for t in np.flatnonzero(row["valid"]):
            explore = rng.random(4) < 0.05
            expected[t, explore] = rng.integers(5, size=explore.sum())
            expected[t, ~row["alive"][t]] = 0
        assert np.array_equal(expected, row["action"])
        if case:
            with pytest.raises(ValueError, match="uncertified"):
                practice.admit(pool, row, "idle", bay_eval.CASES[0])
            with pytest.raises(ValueError, match="map mismatch"):
                practice.admit(pool, row, "idle", None)
        practice.admit(pool, row, "idle", case)
    assert pool.count == 4 and pool.ticks == rows["valid"].sum()
    assert pool.read(np.arange(4)).tobytes() == rows.tobytes()


def test_admission_rejects_wrong_board_or_assignment_even_with_the_expected_label():
    pool = qmix_probe.Replay(TASK, 16, 15, 4)
    specs = pool.expected(0, 4)
    expected = practice.template(specs[0][1])
    for wrong in (
        next(c for c in ROOMS if c.free != expected.free),
        next(c for c in ROOMS if c.free == expected.free and c.starts != expected.starts),
    ):
        rows = bay_policy.collect(Idle(), specs, 0, False, cases=[wrong] * 4)
        with pytest.raises(ValueError, match="uncertified"):
            practice.admit(pool, rows[0], "idle", expected)
    assert pool.count == pool.ticks == 0


def _tree_rows():
    # Extract only the shaping and critic fields from completed feasibility replays.
    rows = np.zeros(len(ROOMS), dtype=TASK.dtype())
    for i, (case, row) in enumerate(zip(ROOMS, rows, strict=True)):
        trace = conflicts.replay(case, _schedule(case, spur=bool(i % 2)))
        n = len(trace["actions"])
        positions = np.array(trace["positions"])
        goals = np.array(case.goals)
        live = (positions != goals).any(-1)
        board = np.ones((9, 9))
        for cell in case.free:
            board[cell] = 0
        row["state"][: n + 1, :81] = board.ravel()
        row["state"][: n + 1, 81:89] = positions.reshape(n + 1, -1) / 9
        row["state"][: n + 1, 89:97] = goals.ravel() / 9
        row["state"][: n + 1, 97:] = row["alive"][: n + 1] = live
        row["valid"][:n] = True
        row["reward"][:n] = (live[:-1] & ~live[1:]).mean(-1)
    return rows


def test_mixed_shaping_and_critic_match_shelf_code_and_independent_bfs():
    specs = qmix_probe.specs(16, 2415, 4, 15, 4)
    shelf = bay_policy.collect(Idle(), specs, 0, False)
    timeout = bay_policy.collect(Idle(), specs, 0, False, cases=ROOMS[:4])
    raw = np.concatenate([shelf, _tree_rows(), timeout])
    original = raw.tobytes()
    distance = np.zeros_like(raw["alive"][4:], dtype=np.int64)
    for row, case, d in zip(raw[4:], ROOMS + ROOMS[:4], distance, strict=True):
        xy = np.rint(row["state"][:, 81:89] * 9).astype(int).reshape(25, 4, 2)
        for i, goal in enumerate(case.goals):
            table = _distances(case.free, goal)
            for tick in np.flatnonzero(row["alive"][:, i]):
                d[tick, i] = table[tuple(xy[tick, i])]
    phi = -0.5 * distance.mean(-1)
    assert not phi[:-4, -1].any() and (phi[-4:, -1] < 0).all()
    expected = raw["reward"][4:].copy()
    expected += (GAMMA * phi[:, 1:] - phi[:, :-1]) * raw["valid"][4:]
    for radio in (False, True):
        reference = bay_policy.augment(shelf, radio)
        assert practice.mixed_batch(shelf, radio).tobytes() == reference.tobytes()
        mixed = practice.mixed_batch(raw, radio)
        assert mixed[:4].tobytes() == reference.tobytes()
        assert np.array_equal(mixed["reward"][4:], expected)
        assert np.array_equal(practice.mixed_batch(raw[4:], radio)["reward"], expected)
        if radio:
            assert np.array_equal(mixed["obs"][..., -1], bay_policy.messages(raw))
    assert raw.tobytes() == original

    state = torch.from_numpy(raw["state"].copy())
    alive = torch.from_numpy(raw["alive"].copy())
    model = bay_policy.learner("plain", 16)
    reference = model.online["mixer"].prior(state[:4], alive[:4])
    practice.extend_mixer(model)
    d = torch.tensor(distance, dtype=torch.float32)
    oracle = ((0.5 * d + GAMMA ** (d - 1)) * alive[4:]).mean(-1)
    for net in (model.online, model.target):
        actual = net["mixer"].prior(state, alive)
        assert torch.equal(actual[:4], reference)
        assert torch.equal(actual[4:], oracle)


def test_fork_preserves_lag_optimizer_objects_and_replay_hooks_without_an_update():
    model = bay_policy.learner("both", 17)
    model.steps = 2400
    # Distinguishable delayed weights and nonempty optimizer state without fitting.
    with torch.no_grad():
        next(model.target["mixer"].parameters()).add_(0.5)
    param = next(model.online["mixer"].parameters())
    model.optim.state[param] = {
        "step": torch.tensor(2400.0),
        "exp_avg": torch.ones_like(param),
        "exp_avg_sq": torch.full_like(param, 2),
    }
    digest = model.digest()
    hooks = tuple(net["actor"]._forward_hooks.copy() for net in (model.online, model.target))
    optim = model.optim
    old = [list(net.parameters()) for net in (model.online, model.target)]
    practice.extend_mixer(model)
    assert model.digest() == digest
    assert model.optim is optim and param in model.optim.state
    for net, params, original_hooks in zip((model.online, model.target), old, hooks, strict=True):
        assert all(a is b for a, b in zip(net.parameters(), params, strict=True))
        assert net["actor"]._forward_hooks == original_hooks
        assert net["mixer"].training == net.training
    assert not any(x.requires_grad for x in model.target.parameters())
