"""Golden one-step parity and short returns at both types of episode boundary."""

import numpy as np
import pytest
import torch

from fleetbench.collector import collect_batch
from fleetbench.learner import GAMMA, Learner, td_target
from fleetbench.world import Task
from scripts import multistep as multi
from scripts.qmix_probe import train_batch


def test_one_step_matches_optimizer_and_target_sync():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        task = Task()
        specs = [(i, i, 0) for i in range(8)]
        data, _ = collect_batch(task, None, specs, 0, teacher=True)
        untouched = data.tobytes()
        a, b = Learner(task, 7), Learner(task, 7)
        a.steps = b.steps = 48
        for _ in range(2):
            assert a.update(train_batch(task, data, "progress")) == multi.update(b, data, n=1)
            assert a.digest() == b.digest()
        assert data.tobytes() == untouched
        assert not b.target["mixer"]._forward_hooks
    finally:
        torch.set_num_threads(old)


def test_discount_endpoint_and_terminal_timeout_precedence():
    rows = np.zeros(3, dtype=Task(horizon=6).dtype())
    rows["valid"][:2, :2] = True
    rows["reward"][:2, :] = [2, 3, 99, 99, 99, 99]
    rows["terminal"][0, 1] = True
    rows["timeout"][1, 1] = True
    rows["valid"][2] = True
    rows["reward"][2] = 1
    rows["terminal"][2, -1] = rows["timeout"][2, -1] = True
    batch, index, factor = multi.prepare(rows, 5)
    values = torch.arange(10, 16).expand(3, 6)
    y = td_target(
        torch.from_numpy(batch["reward"].copy()),
        torch.from_numpy(batch["terminal"].copy()),
        values.gather(1, index) * factor,
    )
    assert y[0, 0].item() == pytest.approx(2 + 3 * GAMMA)
    assert y[0, 1].item() == pytest.approx(3)
    assert y[1, 0].item() == pytest.approx(2 + 3 * GAMMA + 11 * GAMMA**2)
    assert y[1, 1].item() == pytest.approx(3 + 11 * GAMMA)
    assert torch.count_nonzero(y[:2, 2:]) == 0
    total = sum(GAMMA**i for i in range(5))
    assert y[2, 0].item() == pytest.approx(total + 14 * GAMMA**5)
    assert y[2, 1].item() == pytest.approx(total)
    assert y[2, 5].item() == 1


def test_reject_incomplete_episode_or_zero_steps():
    rows = np.zeros(1, dtype=Task().dtype())
    with pytest.raises(ValueError, match="episode"):
        multi.prepare(rows, 5)
    with pytest.raises(ValueError, match="positive"):
        multi.prepare(rows, 0)
