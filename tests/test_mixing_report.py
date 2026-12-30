"""Paired units, replay integrity and the exploratory state-only intervention."""

from copy import deepcopy

import pytest
import torch

from scripts import bay_practice, mixing_offset, mixing_train
from scripts import mixing_report as report


def test_state_offset_retains_only_the_state_term_and_equal_gradients():
    model = mixing_offset.learner(16)
    original = mixing_train.learner("qmix", 16)
    for branch in ("online", "target"):
        net = getattr(model, branch)
        base = getattr(original, branch)
        offset = net["mixer"].model
        z = torch.linspace(0, 1, steps=3 * model.task.state).reshape(3, model.task.state)
        u = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
        alive = torch.tensor([[True, False, True, False], [False] * 4, [True] * 4])
        y = offset(z, u, alive)
        intercept = base["mixer"].model(z, torch.zeros_like(u), alive)
        assert torch.equal(y, intercept + (u * alive).sum(-1))
        assert torch.equal(torch.autograd.grad(y.sum(), u)[0], alive.float())
        assert all(p.requires_grad == (branch == "online") for p in offset.parameters())
    before = model.digest()
    bay_practice.extend_mixer(model)
    assert model.digest() == before
    assert isinstance(model.online["mixer"].model, mixing_offset.StateOffset)
    assert {id(p) for p in model.optim.param_groups[0]["params"]} == {
        id(p) for p in model.online.parameters()
    }


def test_pair_by_case_key_and_direction():
    q = {1: {"y": 1}, 2: {"y": 0}, 3: {"y": 1}, 4: {"y": 0}, 5: {"y": 1}}
    v = {5: {"y": 0}, 4: {"y": 0}, 3: {"y": 0}, 2: {"y": 1}, 1: {"y": 1}}
    assert report.paired(q, v, "y") == {
        "n": 5,
        "qmix": 3,
        "vdn": 2,
        "both": 1,
        "neither": 1,
        "qmix_only": 2,
        "vdn_only": 1,
        "net": 1,
        "delta_pp": 20.0,
    }
    v[6] = v.pop(5)
    with pytest.raises(ValueError, match="unpaired"):
        report.paired(q, v, "y")


def test_exact_reference_uses_six_training_pairs():
    assert report.sign_flip([1, 2, 3, 4, 5, 6]) == 2 / 64
    assert report.sign_flip([-1, -2, -3, -4, -5, -6]) == 2 / 64
    assert report.sign_flip([0] * 6) == 1
    assert report.sign_flip([3, -3, 2, -2, 1, -1]) == 1
    assert report.leave_one([8, 0, 4], 8) == [25.0, 75.0]


def fixture():
    run = {"initial_actor": "same", "parameters": {"actor": 9269}, "versions": {"torch": "same"}}
    events = [
        {
            "ids": [1, 2],
            "scenario": 55,
            "case": None,
            "step": i,
            "bits": 0,
            "policy": "a",
            "epsilon": 0.1,
            "raw": "abc",
            "consumed": "def",
            "train_ticks": i * 20,
        }
        for i in range(1, 7)
    ]
    return events, run, {}


@pytest.mark.parametrize(
    "index,field", [(0, "raw"), (3, "consumed"), (4, "ids"), (5, "scenario"), (5, "case")]
)
def test_pairing_rejects_poisoned_receipts(index, field):
    q = fixture()
    v = deepcopy(q)
    v[0][index][field] = "changed"
    with pytest.raises(ValueError, match="unpaired step"):
        report.check_pair(q, v)


def test_later_live_trajectories_can_diverge():
    q = fixture()
    v = deepcopy(q)
    v[0][4].update(raw="different", consumed="different", policy="b", train_ticks=96)
    report.check_pair(q, v)
