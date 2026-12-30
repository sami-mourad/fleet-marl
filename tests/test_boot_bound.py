"""Check target-only continuation bounds without running an online learning study."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from fleetbench.collector import collect_batch
from fleetbench.learner import Learner
from fleetbench.world import Task
from scripts.boot_bound import clip_bootstrap
from scripts.qmix_probe import potential, train_batch


class Preset(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", values)

    def forward(self, state, utility, alive):
        return self.values


def invoke(learner, rows):
    state = torch.from_numpy(rows["state"][:, 1:].copy())
    alive = torch.from_numpy(rows["alive"][:, 1:].copy())
    return learner.target["mixer"](state, torch.zeros_like(alive).float(), alive)


def test_terminal_at_cap_and_padding_ignored_external_cutoff_clipped():
    task = Task(agents=1, stage=0)
    specs = [(0, 7, 0), (1, 7, 0), (2, 7, 0)]
    teacher, _ = collect_batch(task, None, [specs[0]], 0, teacher=True)
    length = int(teacher["valid"].sum())
    actions = np.zeros((3, task.horizon, 1), dtype=np.uint8)
    actions[0, :length] = teacher["action"][0, :length]
    actions[1, -length:] = teacher["action"][0, :length]
    rows, _ = collect_batch(task, None, specs, 0, recorded=actions)
    assert rows["terminal"][0, length - 1] and not rows["timeout"][0, length - 1]
    assert rows["terminal"][1, -1] and rows["timeout"][1, -1]
    assert not rows["terminal"][2, -1] and rows["timeout"][2, -1]
    lower = torch.tensor(-0.5 * potential(task, rows)[:, 1:], dtype=torch.float32)
    values = lower + 0.25
    values[0, length - 1 :] = -90
    values[1, -1] = 99
    values[2, 0] = lower[2, 0] - 1
    values[2, -1] = lower[2, -1] + 4
    model = Learner(task, 7)
    model.target["mixer"] = Preset(values)
    with clip_bootstrap(model, rows, scale=0.5) as metrics:
        got = invoke(model, rows)
    expected = values.clone()
    expected[2, 0] = lower[2, 0]
    expected[2, -1] = lower[2, -1] + 1
    assert torch.equal(expected, got)
    assert torch.equal(values, invoke(model, rows))
    count = length - 1 + 23 + 24
    assert metrics["timeout_ticks"] == 1 and metrics["bootstrap_ticks"] == count
    assert metrics["lower_rate"] == metrics["upper_rate"] == 1 / count
    assert metrics["upper_excess"] == 3 / count
    json.dumps(metrics, allow_nan=False)


def test_optimizer_state_identical_when_all_values_in_range_and_rows_unchanged():
    task = Task(horizon=3)
    rows, _ = collect_batch(task, None, [(0, 7, 0), (1, 8, 0)], 0, teacher=True)
    before = rows.tobytes()
    rows.flags.writeable = False
    shaped = train_batch(task, rows, "progress")
    middle = torch.tensor(
        -potential(task, rows)[:, 1:] + 0.5 * rows["alive"][:, 1:].mean(-1), dtype=torch.float32
    )
    left, right = Learner(task, 7), Learner(task, 7)
    for learner in (left, right):
        learner.target["mixer"] = Preset(middle)
    reference = left.update(shaped)
    with clip_bootstrap(right, rows) as metrics:
        stats = right.update(shaped)
    assert metrics["lower_count"] == metrics["upper_count"] == 0
    assert stats == reference
    assert left.digest() == right.digest()
    assert before == rows.tobytes()


def test_bounds_shrink_with_retirement_and_hook_is_removed_on_error():
    task = Task(horizon=12)
    rows, _ = collect_batch(task, None, [(0, 7, 0), (1, 8, 0)], 0, teacher=True)
    model = Learner(task, 7)
    values = torch.full((2, 12), 50.0)
    model.target["mixer"] = Preset(values)
    with pytest.raises(ValueError, match="different replay rows"), clip_bootstrap(model, rows):
        invoke(model, rows[::-1])
    assert torch.equal(values, invoke(model, rows))
    with pytest.raises(RuntimeError, match="expected one"), clip_bootstrap(model, rows):
        pass
    with clip_bootstrap(model, rows, scale=0):
        result = invoke(model, rows)
    use = rows["valid"] & ~rows["terminal"]
    ceiling = rows["alive"][:, 1:].mean(-1)
    assert (ceiling[use] < 1).any()
    np.testing.assert_array_equal(result.numpy()[use], ceiling[use])
