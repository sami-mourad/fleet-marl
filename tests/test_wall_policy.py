"""Regression tests for static action handling in live POGEMA and Double-Q replay."""

from itertools import product

import numpy as np
import pytest
import torch

from fleetbench.collector import audit, collect_batch
from fleetbench.learner import GAMMA, SYNC_EVERY
from scripts import bay_policy as bp
from scripts import bay_practice as practice
from scripts import wall_policy as wp


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_all_static_neighborhoods_ignore_peers_and_keep_wait_available():
    stencil = torch.tensor(list(product([False, True], repeat=4)))
    obs = torch.ones(16, 76)  # All peer, goal and message bits set, even at free cells.
    obs[:, [7, 17, 11, 13]] = stencil.float()
    invalid = wp.walls(obs)
    assert not invalid[:, 0].any()
    assert torch.equal(invalid[:, 1:], stencil)
    for top in range(5):
        q = torch.arange(-5.0, 0).roll(top + 1).expand(16, -1)
        free_best = [
            max((i for i in range(5) if not m[i]), key=row.__getitem__)
            for m, row in zip(invalid.tolist(), q.tolist(), strict=True)
        ]
        assert wp.select(q, invalid, "raw").tolist() == [top] * 16
        assert wp.select(q, invalid, "wait").tolist() == [0 if m[top] else top for m in invalid]
        for arm in ("mask", "bridge"):
            assert wp.select(q, invalid, arm).tolist() == free_best
    assert not wp.select(torch.ones(16, 5), invalid, "mask").any()


def test_exploration_keeps_legal_draws_and_redistributes_only_wall_draws():
    class Cycle:
        calls = 0

        def choice(self, choices):
            assert choices.tolist() == [0, 2, 4]
            self.calls += 1
            return choices[(self.calls - 1) % 3]

    # Each proposal occurs three times, so each rejected one sees all legal choices.
    draws = np.repeat(np.arange(5), 3)
    invalid = np.tile([False, True, False, True, False], (len(draws), 1))
    assert np.array_equal(wp.explore(draws, invalid, "raw", None), draws)
    for arm in ("wait", "bridge"):
        out = wp.explore(draws, invalid, arm, None)
        assert out.tolist() == np.repeat([0, 0, 2, 0, 4], 3).tolist()
    aux = Cycle()
    out = wp.explore(draws, invalid, "mask", aux)
    assert aux.calls == 6 and np.bincount(out).tolist() == [5, 0, 5, 0, 5]
    legal = draws % 2 == 0
    assert np.array_equal(out[legal], draws[legal])
    assert np.array_equal(draws, np.repeat(np.arange(5), 3))


class Recorder:
    """Prefer down at the mouth of the practice bay. Up is the second choice."""

    def __init__(self):
        self.history = []

    def tick(self, obs, prev, hidden):
        self.history.append(prev.numpy().copy())
        q = torch.tensor([0.0, 4.0, 5.0, 2.0, 3.0]).expand(*prev.shape, 5).clone()
        q[:, 2:, 4] = 6  # Helpers finish on their first move in the greedy case.
        return q, torch.zeros_like(prev)


@pytest.mark.parametrize("arm,first", [("raw", 2), ("wait", 0), ("mask", 1), ("bridge", 1)])
@pytest.mark.parametrize("eps", [0.0, 1.0])
def test_collector_preserves_proposals_and_feeds_back_only_executed_commands(arm, first, eps):
    actor = Recorder()
    rows, proposals = wp.collect(actor, [(0, 42, 0)], eps, arm, cases=[practice.room(0)])
    actions = rows["action"]
    n = int(rows["valid"].sum())
    assert len(actor.history) == n
    assert (actor.history[0] == 5).all()
    np.testing.assert_array_equal(np.stack(actor.history[1:], 1), actions[:, : n - 1])
    assert proposals[0, 0].tolist() == [2, 2, 4, 4]
    assert wp.wall_moves(rows, proposals)[0, 0, 0]
    if not eps:
        assert actions[0, 0, 0] == first
        assert not proposals[0, 1:, 2:].any() and not actions[0, 1:, 2:].any()
    else:
        # The fixed episode stream draws up, up, right, right. Only B faces a wall.
        # Its independent legal resampling stream chooses left.
        second = {"raw": 1, "wait": 0, "mask": 3, "bridge": 0}[arm]
        assert actions[0, 0].tolist() == [1, second, 4, 4]
    if arm != "raw":
        assert not wp.wall_moves(rows, actions).any()


def test_constrained_replay_rejects_unconverted_wall_commands_before_optimizer_step():
    specs = [(7, 24, 0)]
    rows, _ = wp.collect(Recorder(), specs, 0, "raw")
    audit(wp.T, rows, specs)
    assert wp.wall_moves(rows, rows["action"]).any()
    model = bp.learner("plain", 17)
    initial = model.digest()
    for arm in ("wait", "mask", "bridge"):
        with pytest.raises(ValueError, match="unconverted wall"):
            wp.update(model, bp.augment(rows, False), arm)
        assert model.digest() == initial


def test_raw_collection_and_learning_match_reference_across_target_copy():
    specs = [(i, 37 + i, 0) for i in range(4)]
    model = bp.learner("plain", 16)
    control = bp.learner("plain", 16)
    model.steps = control.steps = SYNC_EVERY - 2
    rows, _ = wp.collect(model.actor, specs, 0.37, "raw")
    reference, _ = collect_batch(wp.T, control.actor, specs, 0.37)
    assert rows.tobytes() == reference.tobytes()
    data = bp.augment(rows, False)
    for _ in range(3):
        assert wp.update(model, data, "raw") == control.update(data)
        assert model.digest() == control.digest()


class LastEntry:
    """A enters on tick 24, changing the set of legal actions at the timeout."""

    tick_index = 0

    def tick(self, obs, prev, hidden):
        q = torch.zeros(1, 4, 5)
        if self.tick_index == 0:
            q[0, 2:, 4] = 1
        if self.tick_index == 23:
            q[0, 0, 1] = 1
        self.tick_index += 1
        return q, torch.zeros_like(prev)


@pytest.mark.parametrize("arm,next_a", [("raw", 1), ("wait", 0), ("mask", 2), ("bridge", 2)])
def test_double_q_gathers_delayed_utility_at_online_choice_on_real_timeout(arm, next_a):
    rows, _ = wp.collect(LastEntry(), [(0, 42, 0)], 0, arm, cases=[practice.room(0)])
    assert rows["timeout"][0, -1] and not rows["terminal"].any()
    assert rows["alive"][0, -1].tolist() == [True, True, False, False]
    data = practice.mixed_batch(rows, False)
    model = bp.learner("plain", 16)
    practice.extend_mixer(model)
    current = torch.tensor([0.0, 5.0, 4.0, 3.0, 2.0])
    delayed = torch.tensor([0.0, 1.0, 2.0, 3.0, 8.0])  # Different winner and values.
    captured = []

    def observe_mixer(module, args, result):
        captured.append((args[1].detach().clone(), result.detach().clone()))

    with torch.no_grad():
        for net, bias in ((model.online, current), (model.target, delayed)):
            net["actor"].head.weight.zero_()
            net["actor"].head.bias.copy_(bias)
            net["mixer"].register_forward_hook(observe_mixer)
    stats = wp.update(model, data, arm)
    (chosen, estimate), (future, next_value) = captured
    executed = torch.from_numpy(rows["action"].copy()).long()
    torch.testing.assert_close(chosen, (current - current.mean())[executed])
    # Up is legal up to the final movement. Inside the bay, only down and stay are legal.
    target = delayed - delayed.mean()
    assert future[0, -2, 0] == target[1]
    assert future[0, -1, 0] == target[next_a]
    assert (future[0, :, 2:] == target[0]).all()
    assert next_value[0, -1] != 0
    td = torch.from_numpy(data["reward"].copy()) + GAMMA * next_value - estimate
    assert stats["abs_td"] == pytest.approx(td.abs().mean().item())
