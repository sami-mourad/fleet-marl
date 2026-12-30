"""Check the pre-action heading link, the silent storage format and local actor controls."""

import itertools

import numpy as np
import pytest
import torch

from fleetbench.collector import audit, collect_batch
from fleetbench.world import Task
from scripts import bay_policy as policy
from scripts import conflicts, qmix_probe

TASK = Task()


def _heading(x, y):
    # POGEMA orders up/down before left/right, so diagonal ties resolve vertically.
    return (int(np.sign(x)), 0) if abs(x) >= abs(y) else (0, int(np.sign(y)))


def test_visible_approaching_peers_only_for_all_clipped_goals_and_distances():
    offsets = [p for p in itertools.product(range(-2, 3), repeat=2) if p != (0, 0)]
    pairs = list(itertools.product(offsets, repeat=2))
    xy = np.zeros((len(pairs), 2, 2), dtype=int)
    obs = np.zeros((len(pairs), 2, 76), dtype=np.float32)
    live = np.ones((len(pairs), 2), dtype=bool)
    opposed = []
    for i, (a, b) in enumerate(pairs):
        for j, (r, c) in enumerate((a, b)):
            obs[i, j, 62 + 5 * r + c] = 1
        xy[i, 1] = _heading(*a)
        opposed.append(tuple(-xy[i, 1]) == _heading(*b))
    assert not policy.signal(obs, xy, live).any()  # Pose alone cannot authorize reception.
    obs[:, :, 25:50] = 1
    for distance in (1, 2):
        out = policy.signal(obs, 4 + distance * xy, live)
        np.testing.assert_array_equal(out, np.repeat(np.array(opposed)[:, None], 2, axis=1))
    for out_of_range in (3 * xy, -xy, xy[..., ::-1]):
        assert not policy.signal(obs, out_of_range, live)[:, 0].any()
    for slot in (0, 1):
        live[:, slot] = False
        assert not policy.signal(obs, xy, live).any()
        live[:, slot] = True


class Recorder:
    """Record the exact actor inputs and execute a known sequence or wait."""

    def __init__(self, tape=None):
        self.tape = tape
        self.inputs = []

    def tick(self, obs, prev, hidden):
        t = len(self.inputs)
        assert obs.shape == (1, 4, 76)
        assert (hidden is None) == (t == 0)
        expected = [5] * 4 if not t else (self.tape[t - 1] if self.tape else [0] * 4)
        assert prev[0].tolist() == list(expected)
        self.inputs.append(obs.numpy().copy())
        q = torch.zeros(1, 4, 5)
        if self.tape:
            q[0, range(4), list(self.tape[t])] = 1
        return q, torch.zeros(1, 4, 32)


def test_pre_action_link_at_reset_disappears_on_bay_entry_and_cost_stops_with_one_live():
    for case in conflicts.fixtures():
        if case.family != "pocket":
            continue
        actor = Recorder(case.witness)
        rows = policy.collect(actor, [(2, 42, 0)], 0, True, cases=[case])
        inputs = np.stack(actor.inputs, axis=1)
        assert rows["terminal"][0, 8] and len(actor.inputs) == 9
        assert inputs[0, 0, :, -1].tolist() == [1, 1, 0, 0]
        assert not inputs[0, 1, :, -1].any()
        assert not rows["obs"][..., -1].any() and not rows["bits"].any()
        np.testing.assert_array_equal(inputs[..., :-1], rows["obs"][:, :9, :, :-1])
        received = policy.messages(rows)
        np.testing.assert_array_equal(received[:, :9], inputs[..., -1])
        assert not received[~rows["alive"]].any()
        # Four senders at t=0, two at t=1..4, then one. Ignore padded frames.
        assert policy.payload(rows) == 2 * (4 + 4 * 2)


def test_timeout_frame_reconstructs_without_charging_or_changing_replay_and_uses_local_goals():
    actor = Recorder()
    specs = [(8, 23, 4)]
    rows = policy.collect(actor, specs, 0, True)
    audit(TASK, rows, specs)
    original = rows.tobytes()
    assert rows["timeout"][0, -1] and policy.payload(rows) == 2 * 4 * 24
    silent = policy.augment(rows, False)
    radio = policy.augment(rows, True)
    assert rows.tobytes() == original
    assert silent.tobytes() == qmix_probe.train_batch(TASK, rows, "progress").tobytes()
    np.testing.assert_array_equal(np.stack(actor.inputs, 1), radio["obs"][:, :-1])
    assert radio["obs"][0, -1, :, -1].tolist() == [0, 1, 0, 1]
    radio["obs"][..., -1] = 0
    assert radio.tobytes() == silent.tobytes()
    # Central goals, reward, earlier commands and agent IDs carry no radio payload.
    expected = policy.messages(rows)
    rows["state"][..., 89:] = 0
    rows["reward"][:] = 1
    rows["action"][:] = 4
    rows["order"][:] = [2, 3, 0, 1]
    np.testing.assert_array_equal(policy.messages(rows), expected)
    # Replacing sender 3's clipped goal with a southbound one cancels the exchange now.
    rows["obs"][0, 3, 3, 50:75] = 0
    rows["obs"][0, 3, 3, 72] = 1
    expected[0, 3] = False
    np.testing.assert_array_equal(policy.messages(rows), expected)


@torch.no_grad()
def test_radio_collector_with_message_weight_zero_matches_original_with_exploration():
    actor = policy.actor_for("both", 16)
    actor.encoder.weight[:, 75].zero_()
    specs = [(i, seed, 4) for i, seed in enumerate((23, 7, 31, 108))]
    original, _ = collect_batch(TASK, actor, specs, 0.37)
    assert policy.messages(original).any()
    for radio in (False, True):
        rows = policy.collect(actor, specs, 0.37, radio)
        assert rows.tobytes() == original.tobytes()
        audit(TASK, rows, specs)


@pytest.mark.parametrize("arm", ["both", "pool_radio"])
@torch.no_grad()
def test_context_is_local_matches_base_at_init_and_recurrent_replay_after_activation(arm):
    model = policy.learner(arm, 21)
    actor = model.actor
    raw = policy.actor_for("plain", 21)
    rows = policy.collect(raw, [(17, 23, 0), (18, 11, 0)], 0.15, True)
    obs = torch.from_numpy(policy.augment(rows, True)["obs"].copy())
    actions = torch.from_numpy(rows["action"].copy()).long()
    prev = torch.full_like(actions[:, 0], 5)
    plain, _ = raw.tick(obs[:, 0], prev)
    assert torch.equal(plain, actor.tick(obs[:, 0], prev)[0])
    assert torch.equal(plain, model.target["actor"].tick(obs[:, 0], prev)[0])
    assert {id(p) for group in model.optim.param_groups for p in group["params"]} == {
        id(p) for p in model.online.parameters()
    }
    actor.readout.weight.copy_(torch.eye(*actor.readout.weight.shape))
    altered, _ = actor.tick(obs[:, 0], prev)
    assert not torch.allclose(plain, altered)
    assert torch.equal(plain, model.target["actor"].tick(obs[:, 0], prev)[0])
    full = actor(obs, actions)
    memory = None
    for t in range(25):
        q, memory = actor.tick(obs[:, t], prev if t == 0 else actions[:, t - 1], memory)
        torch.testing.assert_close(full[:, t], q - q.mean(-1, keepdim=True))
    # A single robot needs only its own local vector, previous actions and memory.
    alone = actor(obs[:1, :, 1:2], actions[:1, :, 1:2])
    torch.testing.assert_close(alone, full[:1, :, 1:2])


@torch.no_grad()
def test_attention_and_pool_use_the_same_visible_set_and_null_option():
    goal = torch.tensor([[1.0, -0.5]])
    visible = torch.zeros(1, 25, dtype=torch.bool)
    visible[0, [3, 5, 22]] = True
    actor = policy.actor_for("attention", 16)
    pooled = policy.actor_for("pool", 16)
    branch = actor.peers
    pts = actor.points[visible[0]]
    ref = branch(goal, pts[None], torch.ones(1, 3, dtype=torch.bool))
    torch.testing.assert_close(actor.context(branch, goal, visible), ref)
    key, value = branch.project(torch.cat((pts, pts.square().sum(-1, keepdim=True)), -1)).chunk(
        2, -1
    )
    mean_score = (branch.query(goal) * key).sum(-1).mean() / key.shape[-1] ** 0.5
    ref_pool = value.sum(0) / (3 + torch.exp(-mean_score))
    torch.testing.assert_close(pooled.context(pooled.peers, goal, visible)[0], ref_pool)
    assert not torch.allclose(ref[0], ref_pool)
    for module in (actor, pooled):
        assert not module.context(module.peers, goal, ~torch.ones_like(visible)).any()
        module.peers.enabled.fill_(False)
        assert not module.context(module.peers, goal, visible).any()
