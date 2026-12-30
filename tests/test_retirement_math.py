"""Independent checks of the training-only retirement prior and Double-Q update."""

import copy
import itertools

import numpy as np
import pytest
import torch

from fleetbench.collector import collect_batch
from fleetbench.learner import GAMMA, state_digest
from fleetbench.world import MOVES, Task, expert, layout, validate
from scripts import qmix_probe as probe
from scripts.retirement import install


def tensor(field):
    return torch.from_numpy(field.copy())


@pytest.fixture(scope="module")
def replay():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        task = Task()
        keys = [(0, 0, 0), (1, 0, 0), (2, 4, 0), (3, 3, 0)]
        demo, _ = collect_batch(task, None, keys, 0, teacher=True)
        actions = demo["action"].copy()
        # Delay the second completion until the last possible tick.
        n = int(demo["valid"][0].sum())
        actions[1] = 0
        actions[1, -n:] = actions[0, :n]
        rows, _ = collect_batch(task, None, keys, 0, recorded=actions)
        validate(task, rows, keys, "train")
        assert rows["terminal"][0, n - 1] and not rows["valid"][0, -1]
        assert rows["terminal"][1, -1] and rows["timeout"][1, -1]
        assert rows["timeout"][2, -1] and rows["alive"][2, -1].any()
        rows.flags.writeable = False
        yield task, rows
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def distances(replay):
    # Walk the simulator teacher's BFS independently of the mixer's lookup table.
    task, rows = replay
    board = layout(task, "train")
    coords = rows["state"][..., task.size**2 : -task.agents]
    coords = np.rint(coords * task.size).astype(int).reshape(*coords.shape[:2], 2, task.agents, 2)
    d = np.zeros(rows["alive"].shape, dtype=np.float32)
    for b, tick, agent in np.argwhere(rows["alive"]):
        pos, goal = coords[b, tick, :, agent]
        while not np.array_equal(pos, goal):
            action = expert(board, pos, goal)
            assert action and d[b, tick, agent] < task.size**2
            pos = pos + MOVES[action]
            d[b, tick, agent] += 1
    assert (d > abs(coords[:, :, 0] - coords[:, :, 1]).sum(-1)).any()
    assert (d == 1).any()
    return torch.from_numpy(d)


def make(task):
    return probe.make_learner(task, 10, "cpu", "progress")


@pytest.mark.parametrize("network", ["online", "target"])
def test_centering_is_local_and_preserves_raw_tick(replay, network):
    task, rows = replay
    model = make(task)
    actor = getattr(model, network)["actor"]
    baseline = copy.deepcopy(actor)
    install(model, "anchor")
    obs, actions = tensor(rows["obs"]), tensor(rows["action"]).long()
    raw = baseline(obs, actions)
    centered = actor(obs, actions)
    torch.testing.assert_close(centered, raw - raw.mean(-1, keepdim=True))
    assert torch.equal(centered.argmax(-1), raw.argmax(-1))
    # Collection uses tick with the same local history and start token.
    prev = torch.full_like(actions[:, 0], 5)
    hidden = None
    for tick, frame in enumerate(obs.unbind(1)):
        q, hidden = actor.tick(frame, prev, hidden)
        torch.testing.assert_close(q, raw[:, tick])
        if tick < task.horizon:
            prev = actions[:, tick]
    obs[:, :, 1:] = 0
    actions[:, :, 1:] = 0
    assert torch.equal(centered[:, :, 0], actor(obs, actions)[:, :, 0])


@pytest.mark.parametrize(
    ("arm", "extra"),
    [("scale", None), ("phi", 0), ("count", 1), ("anchor", "distance")],
)
def test_mixer_prior_uses_initial_team_size_and_true_active_mask(replay, distances, arm, extra):
    task, rows = replay
    model = make(task)
    # Give the delayed and online mixers different residuals.
    with torch.no_grad():
        model.online["mixer"].value[-1].bias.add_(2)
    original = copy.deepcopy(model)
    install(model, arm)
    state, alive = tensor(rows["state"]), tensor(rows["alive"])
    if extra is None:
        prior = torch.zeros_like(distances[..., 0])
    else:
        credit = GAMMA ** (distances - 1) if extra == "distance" else extra
        prior = ((0.5 * distances + credit) * alive).sum(-1) / task.agents
    for net, unwrapped in ((model.online, original.online), (model.target, original.target)):
        u = torch.linspace(-0.5, 0.5, alive.numel()).reshape_as(alive).requires_grad_()
        mixed = net["mixer"](state, u, alive)
        expected = alive.any(-1) * (prior + 0.02 * unwrapped["mixer"](state, u, alive))
        torch.testing.assert_close(mixed, expected)
        gradient = torch.autograd.grad(mixed.sum(), u)[0]
        assert (gradient[alive] > 0).all() and not gradient[~alive].any()
        assert not mixed[~alive.any(-1)].any()
        changed = net["mixer"](state, u.masked_fill(~alive, 100), alive)
        assert torch.equal(mixed, changed)


def test_decentralized_greedy_reaches_joint_maximum_after_retirement(replay):
    task, rows = replay
    model = make(task)
    install(model, "anchor")
    step = 3
    live = tensor(rows["alive"])[0, step]
    assert 0 < live.sum() < task.agents
    q = model.actor(tensor(rows["obs"]), tensor(rows["action"]).long())[0, step]
    feasible = list(itertools.product(*(range(5) if active else [0] for active in live)))
    indices = torch.tensor(feasible)
    greedy = q.argmax(-1).masked_fill(~live, 0)
    selected = q[torch.arange(task.agents), indices]
    state = tensor(rows["state"])[0, step].expand(len(feasible), -1)
    mixed = model.online["mixer"](state, selected, live.expand_as(selected))
    assert mixed[feasible.index(tuple(greedy.tolist()))] == mixed.max()


def test_wrong_geometry_rejected_at_training_boundary(replay):
    task, rows = replay
    model = make(task)
    install(model, "anchor")
    state = tensor(rows["state"])[:, 0]
    state[:, : task.size**2] = tensor(layout(task, "val").ravel())
    alive = tensor(rows["alive"])[:, 0]
    with pytest.raises(ValueError, match="training layout"):
        model.online["mixer"](state, torch.zeros_like(alive).float(), alive)


def test_double_q_huber_and_potential_cancellation_on_real_replay(replay, distances):
    task, rows = replay
    model = make(task)
    # Force online and target argmax apart. Include both Huber regimes.
    with torch.no_grad():
        model.actor.head.bias[0] += 20
        model.target["actor"].head.bias[2] += 20
    bare = copy.deepcopy(model)
    install(model, "anchor")
    batch = probe.train_batch(task, rows, "progress")
    obs, act = tensor(rows["obs"]), tensor(rows["action"]).long()
    state, alive = tensor(rows["state"]), tensor(rows["alive"])
    valid, terminal = tensor(rows["valid"]), tensor(rows["terminal"])
    potential = -0.5 * distances.mean(-1)
    direct = (alive * GAMMA ** (distances - 1)).mean(-1)

    # Compute the TD error in task-reward units, using the original mixers.
    # The same potential appears in Q' and the shaped target and must cancel.
    with torch.no_grad():
        q = bare.actor(obs, act)
        lag = bare.target["actor"](obs, act)
        best = q[:, 1:].argmax(-1).masked_fill(~alive[:, 1:], 0)
        assert (best[alive[:, 1:]] != lag[:, 1:].argmax(-1)[alive[:, 1:]]).all()
        q -= q.mean(-1, keepdim=True)
        lag -= lag.mean(-1, keepdim=True)
        current = q[:, :-1].gather(-1, act.unsqueeze(-1)).squeeze(-1)
        future = lag[:, 1:].gather(-1, best.unsqueeze(-1)).squeeze(-1)
        value = direct[:, :-1] + 0.02 * bare.online["mixer"](state[:, :-1], current, alive[:, :-1])
        next_value = direct[:, 1:] + 0.02 * bare.target["mixer"](state[:, 1:], future, alive[:, 1:])
        error = value - (tensor(rows["reward"]) + GAMMA * (~terminal) * next_value)
        assert abs(next_value[2, -1]) > 0.1  # external cutoff must bootstrap
        estimate = model.online["mixer"](state[:, :-1], current, alive[:, :-1])
        delayed = model.target["mixer"](state[:, 1:], future, alive[:, 1:])
        torch.testing.assert_close((estimate + potential[:, :-1])[valid], value[valid])
        shaped_error = estimate - (tensor(batch["reward"]) + GAMMA * (~terminal) * delayed)
        torch.testing.assert_close(shaped_error[valid], error[valid], atol=2e-6, rtol=1e-5)
        absolute = error[valid].abs()
        assert (absolute > 1).any() and (absolute < 1).any()
        huber = torch.where(absolute < 1, 0.5 * absolute.square(), absolute - 0.5)

    # Deliberately poison padding and the otherwise-zero continuation after completion.
    # Both must be excluded even when completion coincides with the time limit.
    poisoned = copy.deepcopy(model)
    dirty = batch.copy()
    dirty["reward"][~rows["valid"]] = 1000
    poisoned.target["mixer"].register_forward_hook(
        lambda _m, args, y: y.masked_fill(~args[2].any(-1), 1000)
    )
    stats = model.update(batch)
    assert stats == poisoned.update(dirty)
    assert model.digest() == poisoned.digest()
    assert stats["sampled_ticks"] == int(valid.sum())
    assert stats["grad_norm"] > 0
    assert stats["loss"] == pytest.approx(float(huber.mean()), abs=2e-6)
    assert stats["abs_td"] == pytest.approx(float(absolute.mean()), abs=2e-6)


@pytest.mark.parametrize(
    ("arm", "retain_adam"), [("control", True), ("reset", False), ("keep", True), ("anchor", False)]
)
def test_install_preserves_existing_lag_and_specified_optimizer_state(replay, arm, retain_adam):
    task, rows = replay
    model = make(task)
    batch = probe.train_batch(task, rows, "progress")
    model.update(batch)
    old_optimizer = state_digest(model.optim.state_dict())
    current, delayed = (
        state_digest(list(net.parameters())) for net in (model.online, model.target)
    )
    assert current != delayed
    model.steps = 49
    install(model, arm)
    assert state_digest(list(model.online.parameters())) == current
    assert state_digest(list(model.target.parameters())) == delayed
    assert (state_digest(model.optim.state_dict()) == old_optimizer) == retain_adam
    if not retain_adam:
        assert not model.optim.state
    assert model.update(batch)["step"] == 50
    assert state_digest(model.online.state_dict()) == state_digest(model.target.state_dict())
    assert state_digest(list(model.online.parameters())) != current
    assert not any(p.requires_grad for p in model.target.parameters())
