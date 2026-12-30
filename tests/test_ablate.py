"""Small CPU controls for interventions on the post-512 QMIX learner."""

import copy
import io
import itertools
import json

import numpy as np
import pytest
import torch

from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import GAMMA, Learner, state_digest
from fleetbench.world import Task
from scripts import ablate


@pytest.fixture(scope="module")
def batch():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        task = Task(horizon=3)
        rows, _ = collect_batch(task, None, [(0, 7, 0), (1, 8, 0)], 0, teacher=True)
        rows.flags.writeable = False
        yield task, rows
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize(
    ("mode", "copies"),
    [
        ("hard10", {520, 550, 600}),
        ("hard50", {550, 600}),
        ("hard200", {600}),
        ("hold", set()),
        ("ema", set()),
    ],
)
def test_post_step_target_schedule_crosses_automatic_sync(batch, mode, copies):
    task, raw = batch
    rows = ablate.reward(task, raw, 1.0)
    learner = Learner(task, 10)
    learner.update(rows)  # create a genuine lag and nonempty Adam state
    # Advance just the schedule clock between three short boundary probes.
    for boundary in (520, 550, 600):
        learner.steps = boundary - 2
        for step in (boundary - 1, boundary, boundary + 1):
            before = copy.deepcopy(learner.target.state_dict())
            reference = copy.deepcopy(learner)
            expected = reference.update(rows)
            actual = ablate.update(learner, rows, mode)
            assert expected["grad_norm"] > 0
            assert actual == {**expected, "target_copy": step in copies}
            assert actual["step"] == step
            assert state_digest(learner.optim.state_dict()) == state_digest(
                reference.optim.state_dict()
            )
            current = learner.online.state_dict()
            assert state_digest(current) == state_digest(reference.online.state_dict())
            assert state_digest(current) != state_digest(before)
            assert not any(p.requires_grad for p in learner.target.parameters())
            for key, value in learner.target.state_dict().items():
                if mode == "ema":
                    # At 550 and 600 the built-in copy must be undone before smoothing.
                    wanted = (49 * before[key].double() + 2 * current[key].double()) / 51
                    torch.testing.assert_close(value, wanted.float(), rtol=2e-7, atol=1e-8)
                else:
                    assert torch.equal(value, current[key] if step in copies else before[key])


def test_unknown_target_cannot_commit_a_step(batch):
    task, raw = batch
    learner = Learner(task, 10)
    learner.steps = 549
    before = learner.digest()
    with pytest.raises(ValueError, match="unknown target"):
        ablate.update(learner, raw, "hard0")
    assert learner.digest() == before


@pytest.mark.parametrize("scale", [0, 0.5, 1])
def test_shaping_scale_keeps_arrivals_padding_and_external_cutoffs(scale):
    task = Task(agents=1, stage=0)
    keys = [(0, 7, 0), (1, 7, 0)]
    teacher, _ = collect_batch(task, None, keys, 0, teacher=True)
    actions = teacher["action"].copy()
    actions[1] = 0  # force timeout with an unfinished goal
    raw, _ = collect_batch(task, None, keys, 0, recorded=actions)
    before = raw.tobytes()
    raw.flags.writeable = False
    result = ablate.reward(task, raw, scale)
    assert raw.tobytes() == before
    # On this obstacle-free map a shortest-path teacher shortens distance by one each tick.
    length = int(raw["valid"][0].sum())
    assert 1 <= length < task.horizon and raw["terminal"][0, length - 1]
    assert raw["timeout"][1, -1] and not raw["terminal"][1, -1]
    distance = np.maximum(length - np.arange(task.horizon + 1), 0)
    phi = -0.5 * np.stack([distance, np.full_like(distance, length)])
    expected = raw["reward"] + scale * (GAMMA * phi[:, 1:] - phi[:, :-1])
    np.testing.assert_allclose(result["reward"], expected, atol=1e-7)
    assert result["reward"][0, length - 1] == 1 + 0.5 * scale
    assert not result["reward"][0, length:].any()
    for key in raw.dtype.names:
        if key != "reward":
            np.testing.assert_array_equal(result[key], raw[key])


def test_data_target_reward_factorial_has_exactly_one_control_per_cell():
    cells = [
        ("tape" if name == "control" else arm.data, arm.target, arm.scale)
        for name, arm in ablate.ARMS.items()
        if name == "control" or arm.data in ("static", "tape")
    ]
    expected = set(itertools.product(("static", "tape"), ("hard50", "hold"), (0, 1)))
    assert len(cells) == 8 and set(cells) == expected
    assert ablate.ARMS["control"] == ablate.Arm()
    assert all((s - ablate.START) % ablate.WAVE == 0 for s in ablate.SNAPS)
    assert set(ablate.FRESH) <= set(ablate.SNAPS)


def test_fresh_scenarios_are_scheduled_and_evaluation_does_not_change_learning(batch):
    task, rows = batch
    model = Learner(task, 10)
    actor = copy.deepcopy(model.actor).eval()
    model.update(rows)
    before = model.digest()
    for step, groups in [(600, ["val"]), (720, ["val", "fresh"])]:
        log = io.StringIO()
        result = ablate.assess(model, actor, rows, step, log, scale=0.5)
        assert model.digest() == before
        assert result["actor"] == actor_hash(model.actor)
        records = list(map(json.loads, log.getvalue().splitlines()))
        assert [r["group"] for r in records] == groups
        for record in records:
            group, cases = record["group"], record["cases"]
            first = 1000 if group == "val" else 3000
            assert [c["seed"] for c in cases] == list(range(first, first + 100))
            assert result[group]["arrivals"] == sum(c["arrivals"] for c in cases)
