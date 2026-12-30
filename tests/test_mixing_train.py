"""Independent checks of the masked QMIX and additive VDN comparison."""

from itertools import product

import numpy as np
import pytest
import torch

from fleetbench.collector import actor_hash
from fleetbench.learner import GAMMA, LR, SYNC_EVERY, Mixer, state_digest
from scripts import bay_policy, bay_practice, mixing_train, wall_policy, wall_train
from scripts.retirement import ARMS as RETIREMENT


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def test_additive_mixer_masks_every_retirement_pattern_and_ignores_state():
    mixer = mixing_train.AdditiveMixer()
    assert not list(mixer.parameters())
    alive = torch.tensor(list(product((False, True), repeat=4))).reshape(2, 8, 4)
    state = torch.zeros(2, 8, bay_policy.TASK.state)
    u = torch.tensor([-2.5, 3.5, 4.0, -1.0]).repeat(2, 8, 1).requires_grad_()
    expected = u.detach().masked_fill(~alive, 0).sum(-1)
    mixed = mixer(state, u, alive)
    assert torch.equal(mixed, expected)
    assert torch.equal(mixer(state + 1, u.masked_fill(~alive, 777), alive), expected)
    assert torch.equal(torch.autograd.grad(mixed.sum(), u)[0], alive.float())


def test_training_contract_changes_only_the_mixer():
    for arm in ("qmix", "vdn"):
        plan = mixing_train.config(arm, 16)
        assert plan.pop("mixer") == arm
        assert plan == wall_train.config("mask", 16)
    with pytest.raises(ValueError, match="unknown mixer"):
        mixing_train.learner("other", 16)


def test_initial_actor_collection_centering_and_first_qmix_update_match_reference():
    seed = 17
    baseline = bay_policy.learner("plain", seed)
    qmix = mixing_train.learner("qmix", seed)
    vdn = mixing_train.learner("vdn", seed)
    assert baseline.digest() == qmix.digest()
    assert mixing_train.sizes(qmix)["mixer"] > 0
    assert mixing_train.sizes(vdn) == {"actor": mixing_train.sizes(qmix)["actor"], "mixer": 0}
    actor = bay_policy.actor_for("plain", seed)
    specs = [(0, 17, 0), (1, 23, 0)]
    rows, proposals = wall_policy.collect(actor, specs, 0.37, "mask")
    obs = torch.from_numpy(rows["obs"].copy())
    actions = torch.from_numpy(rows["action"].copy()).long()
    with torch.no_grad():
        raw = actor(obs, actions)
        centered = raw - raw.mean(-1, keepdim=True)
        for model in (qmix, vdn):
            for network in (model.online, model.target):
                assert actor_hash(network["actor"]) == actor_hash(actor)
                # Frozen target parameters can change CPU rounding at float32 precision.
                replay = network["actor"](obs, actions)
                torch.testing.assert_close(replay, centered, atol=1e-7, rtol=1e-6)
                peer = baseline.online if network.training else baseline.target
                assert torch.equal(replay, peer["actor"](obs, actions))
            collected, greedy = wall_policy.collect(model.actor, specs, 0.37, "mask")
            assert collected.tobytes() == rows.tobytes()
            np.testing.assert_array_equal(greedy, proposals)

    data = bay_policy.augment(rows, False)
    assert wall_policy.update(qmix, data, "mask") == wall_policy.update(baseline, data, "mask")
    assert qmix.digest() == baseline.digest()


class Passage:
    """A shelters on tick one, B passes, the helpers retire and A exits on tick four."""

    def __init__(self):
        self.t = 0

    def tick(self, obs, prev, hidden):
        actions = ([1, 0, 0, 2, 4, 4, 4, 4, 4][self.t], 3, 4, 4)
        self.t += 1
        q = torch.zeros(1, 4, 5)
        q[0, torch.arange(4), list(actions)] = 1
        return q, torch.zeros_like(prev)


@pytest.fixture(scope="module")
def passage():
    rows, _ = wall_policy.collect(Passage(), [(0, 42, 0)], 0, "mask", cases=[bay_practice.room(0)])
    assert rows["terminal"][0, 8] and not rows["blocked"].any()
    return rows


@pytest.mark.parametrize("network", ["online", "target"])
def test_practice_preserves_initial_team_prior_and_adds_only_live_utilities(passage, network):
    vdn = mixing_train.learner("vdn", 16)
    bay_practice.extend_mixer(vdn)
    mixer = getattr(vdn, network)["mixer"]
    assert isinstance(mixer.model, mixing_train.AdditiveMixer)
    state = torch.from_numpy(passage["state"].copy())
    alive = torch.from_numpy(passage["alive"].copy())
    # Remaining path lengths counted directly on this fixture, including the detour.
    d = torch.zeros_like(alive, dtype=torch.float)
    d[0, :9, 0] = torch.tensor([5, 6, 6, 6, 5, 4, 3, 2, 1])
    d[0, :5, 1] = torch.tensor([5, 4, 3, 2, 1])
    d[0, 0, 2:] = 1
    assert torch.equal(alive, d > 0)
    prior = ((0.5 * d + GAMMA ** (d - 1)) * alive).sum(-1) / 4
    u = torch.tensor([-1.0, 2.0, 3.0, 4.0]).repeat(1, 25, 1).requires_grad_()
    value = mixer(state, u, alive)
    torch.testing.assert_close(value, prior + 0.02 * u.masked_fill(~alive, 0).sum(-1))
    assert not value[0, 9:].any()
    assert torch.equal(torch.autograd.grad(value.sum(), u)[0], 0.02 * alive.float())


def assert_bindings(model, kind):
    params = tuple(model.online.parameters())
    assert isinstance(model.optim, torch.optim.Adam)
    assert model.optim.param_groups[0]["lr"] == LR
    bound = [p for group in model.optim.param_groups for p in group["params"]]
    assert list(map(id, bound)) == list(map(id, params))
    assert all(p.requires_grad for p in params)
    assert set(params).isdisjoint(model.target.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.target.parameters())
    for net in (model.online, model.target):
        mixer = net["mixer"]
        assert isinstance(mixer.model, kind)
        assert mixer.variant == RETIREMENT["anchor"]
        assert mixer.model.training == net.training


@pytest.mark.parametrize(("arm", "kind"), [("qmix", Mixer), ("vdn", mixing_train.AdditiveMixer)])
def test_adam_binding_and_delayed_target_copy_survive_practice_transition(arm, kind, passage):
    model = mixing_train.learner(arm, 16)
    assert_bindings(model, kind)
    rows, _ = wall_policy.collect(model.actor, [(0, 31, 0)], 0.3, "mask")
    initial = state_digest(model.target.state_dict())
    assert initial == state_digest(model.online.state_dict())
    # Place the counter just before a target copy. Only two updates are needed.
    model.steps = SYNC_EVERY - 2
    first = wall_policy.update(model, bay_policy.augment(rows, False), "mask")
    assert first["step"] == SYNC_EVERY - 1 and first["grad_norm"] > 0
    assert state_digest(model.online.state_dict()) != initial
    assert state_digest(model.target.state_dict()) == initial
    previous = model.digest()
    params = list(map(id, model.online.parameters()))
    bay_practice.extend_mixer(model)
    assert model.digest() == previous
    assert list(map(id, model.online.parameters())) == params
    assert_bindings(model, kind)
    assert set(model.optim.state) == set(model.online.parameters())
    mixed = bay_practice.mixed_batch(np.concatenate([rows, passage]), False)
    stats = wall_policy.update(model, mixed, "mask")
    assert stats["step"] == SYNC_EVERY and stats["grad_norm"] > 0
    assert state_digest(model.target.state_dict()) == state_digest(model.online.state_dict())
    assert all(int(s["step"]) == 2 for s in model.optim.state.values())
    assert_bindings(model, kind)


def test_vdn_first_update_matches_masked_double_q_in_arrival_reward_units(passage):
    model = mixing_train.learner("vdn", 17)
    bay_practice.extend_mixer(model)
    data = bay_practice.mixed_batch(passage, False)
    obs = torch.from_numpy(passage["obs"].copy())
    actions = torch.from_numpy(passage["action"].copy()).long()
    live = torch.from_numpy(passage["alive"].copy())
    valid = torch.from_numpy(passage["valid"].copy())
    with torch.no_grad():
        # Different greedy rankings force evaluation of the online choice by the target.
        model.actor.head.bias[1] += 3
        model.target["actor"].head.bias[3] += 3
        raw = model.actor.forward(obs, actions)
        delayed = model.target["actor"].forward(obs, actions)
        invalid = obs[:, 1:, :, [12, 7, 17, 11, 13]].bool()
        invalid[..., 0] = False
        best = raw[:, 1:].masked_fill(invalid, -torch.inf).argmax(-1)
        assert invalid[0, 0, 0, 1] and best[0, 0, 0] != 1
        assert (best != delayed[:, 1:].argmax(-1))[live[:, 1:]].any()
        chosen = (
            (raw - raw.mean(-1, keepdim=True))[:, :-1].gather(-1, actions[..., None]).squeeze(-1)
        )
        future = (
            (delayed - delayed.mean(-1, keepdim=True))[:, 1:]
            .gather(-1, best[..., None])
            .squeeze(-1)
        )

        # The static potential cancels. Only discounted arrivals and the residual remain.
        xy = (
            (torch.from_numpy(passage["state"][..., 81:97].copy()) * 9)
            .round()
            .reshape(1, 25, 2, 4, 2)
        )
        distance = (xy[:, :, 0] - xy[:, :, 1]).abs().sum(-1)
        arrivals = (GAMMA ** (distance - 1) * live).sum(-1) / 4
        q = arrivals[:, :-1] + 0.02 * (chosen * live[:, :-1]).sum(-1)
        delayed_q = arrivals[:, 1:] + 0.02 * (future * live[:, 1:]).sum(-1)
        reward = torch.from_numpy(passage["reward"].copy())
        error = (q - reward - GAMMA * delayed_q)[valid].abs()
        loss = torch.where(error < 1, 0.5 * error.square(), error - 0.5)
    result = wall_policy.update(model, data, "mask")
    assert result["step"] == 1
    assert result["loss"] == pytest.approx(float(loss.mean()), abs=1e-6)
    assert result["abs_td"] == pytest.approx(float(error.mean()), abs=1e-6)
