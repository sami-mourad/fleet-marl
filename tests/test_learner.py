"""Regression gates for the learner and the online episode stream."""

import hashlib
import itertools
import json

import numpy as np
import pytest
import torch

from fleetbench.collector import collect_batch
from fleetbench.learner import GAMMA, Learner, Mixer, state_digest, td_target
from fleetbench.online import Replay, _spec, run
from fleetbench.world import Task, collect


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_monotone_mixer_and_exact_joint_maximum():
    task = Task(agents=2)
    mixer = Mixer(task)
    state = torch.linspace(-1, 1, task.state)[None]
    utilities = torch.tensor([[1.0, 0.2]], requires_grad=True)
    alive = torch.tensor([[True, False]])
    mixer(state, utilities, alive).backward()
    assert utilities.grad[0, 0] > 0
    assert utilities.grad[0, 1] == 0

    q = torch.tensor([[0.8, 0.2, 0.0, -1.0, 0.4], [0.1, 0.3, 0.0, 0.6, -0.2]])
    joint = torch.tensor(list(itertools.product(*q.tolist())), requires_grad=True)
    values = mixer(state, joint, torch.ones_like(joint))
    values.sum().backward()
    assert torch.all(joint.grad >= 0)
    greedy = mixer(state, q.amax(dim=1)[None], torch.ones_like(utilities))
    torch.testing.assert_close(greedy.squeeze(), values.max())


def test_replay_unroll_matches_collection_without_state_leakage():
    task = Task(horizon=4)
    actor = Learner(task, 3).actor
    specs = [(i, 8 + i, 0) for i in range(3)]
    rows, _ = collect_batch(task, actor, specs, 0.7)
    obs = torch.from_numpy(rows["obs"].copy())
    actions = torch.from_numpy(rows["action"].copy()).long()
    q = actor(obs, actions)
    h = None
    prev = torch.full_like(actions[:, 0], 5)
    for i in range(task.horizon + 1):
        step, h = actor.tick(obs[:, i], prev, h)
        torch.testing.assert_close(step, q[:, i])
        if i < task.horizon:
            prev = actions[:, i]

    rows["state"][:] = np.nan
    changed = actions.clone()
    changed[:, 1] = (changed[:, 1] + 1) % 5
    altered = actor(torch.from_numpy(rows["obs"].copy()), changed)
    torch.testing.assert_close(altered[:, :2], q[:, :2], atol=0, rtol=0)
    assert not torch.equal(altered[:, 2], q[:, 2])


def test_external_timeout_bootstraps_and_terminal_wins_at_cap():
    reward = torch.tensor([1.0, 0.0])
    terminal = torch.tensor([True, False])
    values = torch.tensor([3.0, 3.0])
    torch.testing.assert_close(td_target(reward, terminal, values), torch.tensor([1.0, 3 * GAMMA]))


def test_padding_mask_and_target_sync():
    task = Task(agents=1, stage=0)
    rows, _ = collect_batch(task, None, [(0, 7, 0)], 0, teacher=True)
    assert not rows["valid"].all()
    # Probe loss masking in isolation. Admission separately rejects dirty padding.
    dirty = rows.copy()
    dirty["reward"][~dirty["valid"]] = 100
    a, b = Learner(task, 12), Learner(task, 12)
    initial = state_digest(a.target.state_dict())
    assert a.update(rows) == b.update(dirty)
    assert a.digest() == b.digest()
    assert state_digest(a.target.state_dict()) == initial
    assert state_digest(a.online.state_dict()) != initial
    a.steps = 49
    a.update(rows)
    assert state_digest(a.target.state_dict()) == state_digest(a.online.state_dict())


def test_nonfinite_update_is_not_committed():
    task = Task(horizon=1)
    rows, _ = collect_batch(task, None, [(0, 7, 0)], 0, teacher=True)
    learner = Learner(task, 3)
    initial = learner.digest()
    rows["obs"][0, 0, 0, 0] = np.nan
    with pytest.raises((RuntimeError, FloatingPointError)):
        learner.update(rows)
    assert learner.digest() == initial


def test_replay_rejects_stale_keys_and_duplicate_writes():
    task = Task(horizon=2)
    replay = Replay(task, 10, capacity=2)
    for i in range(3):
        row, _ = collect(task, None, _spec(10, i), "scripted", 0, teacher=True)
        replay.append(row, "scripted")
    with pytest.raises(ValueError):
        replay.append(row, "scripted")
    with pytest.raises(ValueError, match="stale"):
        replay.read([0])
    np.testing.assert_array_equal(replay.read([2, 1])["episode"], [2, 1])
    replay.rows[0]["episode"] = 0
    with pytest.raises(ValueError, match="owner"):
        replay.read([2])


def _updates(folder, after):
    for line in (folder / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "update" and event["step"] > after:
            yield {k: v for k, v in event.items() if not k.endswith("_ns")}


def test_exact_restart_at_37_and_checkpoint_rejection(tmp_path):
    task = Task(horizon=3)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir()
    resumed.mkdir()
    result = run(full, task, 7, 51)
    checkpoint = full / result["checkpoint"]
    after = run(resumed, task, 7, 51, resume=checkpoint)
    assert after["initial_step"] == 37
    assert result["heldout"] is None
    assert result["state_sha256"] == after["state_sha256"]
    assert result["digest"] == after["digest"]
    expected = list(_updates(full, 37))
    assert len(expected) == 14
    assert expected == list(_updates(resumed, 37))
    with pytest.raises(ValueError, match="plan"):
        run(tmp_path, task, 8, 51, resume=checkpoint)

    # Corrupt a replay owner while leaving the outer file checksum consistent.
    changed = torch.load(checkpoint, weights_only=True, map_location="cpu")
    changed["replay"]["storage"][0] += 1
    torch.save(changed, checkpoint)
    manifest = checkpoint.with_suffix(".json")
    record = json.loads(manifest.read_text())
    record["file_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="inconsistent"):
        run(tmp_path, task, 7, 51, resume=checkpoint)


def test_tick_cap_stops_after_a_complete_episode(tmp_path):
    report = run(tmp_path, Task(horizon=3), 7, 30, tick_budget=49)
    assert 49 <= report["ticks"] <= 51
    assert report["steps"] < 30
    assert report["checkpoint"] is None
