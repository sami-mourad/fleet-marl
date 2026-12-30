"""Fixed-history metrics beside the real learner, with no extra learning runs."""

import json

import numpy as np
import pytest
import torch

from fleetbench.collector import collect_batch
from fleetbench.learner import Learner
from fleetbench.world import Task
from scripts import qmix_probe
from scripts.value_probe import _values, fixed_probe


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def episodes():
    task = Task()
    rows, _ = collect_batch(task, None, [(i, i, 0) for i in range(4)], 0, teacher=True)
    rows.flags.writeable = False
    return task, rows


@pytest.mark.parametrize("scale", [0.0, 0.25, 1.0])
def test_fixed_input_matches_training_td_without_mutation(episodes, scale):
    task, rows = episodes
    learner = Learner(task, seed=18)
    learner.update(rows)
    before = learner.digest(), rows.tobytes()
    grads = [p.grad.clone() for p in learner.online.parameters()]
    rng = torch.random.get_rng_state()
    result = fixed_probe(learner, rows, scale=scale)
    assert result == fixed_probe(learner, rows, scale=scale)
    assert all(isinstance(v, (int, float)) for v in result.values())
    json.dumps(result, allow_nan=False)
    assert (learner.digest(), rows.tobytes()) == before
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(p.grad, grad) for p, grad in zip(learner.online.parameters(), grads))
    assert learner.actor.training and not learner.target.training
    assert result["q_disagreement_mae"] > 0
    shaped = qmix_probe.train_batch(task, rows, "progress")
    shaped["reward"] = rows["reward"] + scale * (shaped["reward"] - rows["reward"])
    assert result["abs_td"] == pytest.approx(learner.update(shaped)["abs_td"], abs=1e-6)


def test_retired_agents_and_padding_do_not_count(episodes):
    task, rows = episodes
    learner = Learner(task, seed=3)
    with torch.no_grad():
        learner.actor.head.weight.zero_()
        learner.actor.head.bias.copy_(torch.tensor([2.0, 0, 0, 0, 0]))
    result = fixed_probe(learner, rows)
    assert result["valid_ticks"] == rows["valid"].sum() < len(rows) * task.horizon
    assert result["bootstrap_ticks"] == (rows["valid"] & ~rows["terminal"]).sum()
    assert result["active_decisions"] == (rows["alive"][:, :-1] & rows["valid"][:, :, None]).sum()
    assert result["active_decisions"] < result["valid_ticks"] * task.agents
    assert result["utility_gap"] == 2
    assert result["greedy_wait_fraction"] == 1
    assert result["greedy_toward_fraction"] == 0
    assert result["toward_utility_advantage"] == -2
    assert result["greedy_logged_agreement"] == 0


def test_shortest_path_action_is_scored_and_true_terminal_wins_at_cap():
    task = Task(agents=1, stage=0, horizon=1)
    # The open board samples two distinct cells in row-major order.
    for seed in range(500):
        cells = np.random.default_rng(seed).choice(81, size=2, replace=False)
        positions = np.column_stack(np.divmod(cells, 9))
        if abs(positions[0] - positions[1]).sum() == 1:
            break
    rows, _ = collect_batch(task, None, [(0, seed, 0)], 0, teacher=True)
    assert rows["terminal"].all() and rows["timeout"].all()
    learner = Learner(task, seed=4)
    with torch.no_grad():
        learner.actor.head.weight.zero_()
        learner.actor.head.bias.zero_()
        learner.actor.head.bias[int(rows["action"][0, 0, 0])] = 3
    result = fixed_probe(learner, rows)
    assert result["greedy_toward_fraction"] == result["greedy_logged_agreement"] == 1
    assert result["toward_utility_advantage"] == 3
    assert result["bootstrap_ticks"] == 0 and result["q_next_online_mean"] is None
    assert result["q_disagreement_mae"] is None
    assert result["q_taken_unshaped_mean"] == pytest.approx(result["q_taken_mean"] - 0.5)


def test_scale_off_and_continuing_timeout(episodes):
    task = Task(horizon=1)
    rows, _ = collect_batch(task, None, [(0, 7, 0)], 0, teacher=True)
    assert rows["timeout"].all() and not rows["terminal"].any()
    learner = Learner(task, seed=4)
    result = fixed_probe(learner, rows, scale=0)
    assert result["bootstrap_ticks"] == 1
    assert result["q_disagreement_mae"] == 0
    assert result["q_next_target_mean"] == result["q_next_target_unshaped_mean"]
    with pytest.raises(ValueError, match="scale"):
        fixed_probe(learner, rows, scale=np.inf)
    task, rows = episodes
    with pytest.raises(ValueError, match="unshaped"):
        fixed_probe(Learner(task, 3), qmix_probe.train_batch(task, rows, "progress"))


def test_unshaping_checks_upper_and_lower_limits():
    q = np.array([1.5, 2.0, 1.2, 2.1])
    phi = np.full_like(q, -1.5)
    bounds = _values("q", q, phi, np.full_like(q, 0.5))
    assert bounds["q_above_bound_fraction"] == 0.25
    assert bounds["q_below_bound_fraction"] == 0.25
