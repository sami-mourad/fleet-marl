"""Relative geometry, information boundaries and recurrent learning contracts."""

import copy

import pytest
import torch

from fleetbench.collector import collect_batch
from fleetbench.learner import Learner
from fleetbench.world import Task
from scripts.spatial import Actor, SpatialEncoder, VelocityHead


@pytest.fixture
def actor():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        return Actor(Task()).eval()


def scene():
    goal = torch.tensor([[0.2, -0.6]])
    walls = torch.tensor([[[0.3, 0.7], [0.5, -0.2], [-0.2, -0.8]]])
    peers = torch.tensor([[[-0.6, 0.4], [0.8, 0.0]]])
    return goal, walls, torch.tensor([[True, False, True]]), peers, torch.tensor([[True, True]])


def test_points_unordered_and_missing_values_excluded_before_projection(actor):
    spatial = actor.spatial
    g, w, wm, p, pm = scene()
    expected = spatial(g, w, wm, p, pm)
    w[:, 1] = float("nan")
    order = [2, 0, 1]
    reordered = spatial(g, w[:, order], wm[:, order], p.flip(1), pm.flip(1))
    torch.testing.assert_close(expected, reordered)
    absent = spatial(g, w, wm, torch.full_like(p, float("nan")), torch.zeros_like(pm))
    empty = spatial(g, w, wm, p[:, :0], pm[:, :0])
    torch.testing.assert_close(absent, empty)
    assert torch.isfinite(empty).all()
    assert not torch.allclose(absent, expected)
    assert not torch.allclose(spatial.peers(g, p, pm), spatial.peers(-g, p, pm))


@pytest.mark.parametrize("branch", ["walls", "peers"])
def test_attention_independently_ablatable(actor, branch):
    g, w, wm, p, pm = scene()
    model = actor.spatial
    getattr(model, branch).enabled.fill_(False)
    expected = model(g, w, wm, p, pm)
    walls_disabled = branch == "walls"
    altered_w, altered_p = (-w, p) if walls_disabled else (w, -p)
    torch.testing.assert_close(model(g, altered_w, wm, altered_p, pm), expected)
    assert not torch.allclose(model(g, -w, wm, -p, pm), expected)
    restored = SpatialEncoder()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(g, w, wm, p, pm), expected)


def test_local_actor_ignores_message_and_observations_of_other_agents(actor):
    obs = torch.zeros(2, 4, 76)
    obs[..., [12, 37, 48, 69]] = 1
    prev = torch.full((2, 4), 5)
    q, h = actor.tick(obs, prev)
    goal, _, walls, _, peers = actor.tokens(obs)
    assert walls.sum().item() == 8
    assert peers.sum().item() == 8
    assert not peers[..., 12].any()
    torch.testing.assert_close(goal[0, 0], torch.tensor([0.5, 1.0]))
    obs[..., 75] = float("nan")
    obs[:, 1:, :75] = 0
    alt_q, alt_h = actor.tick(obs, prev)
    torch.testing.assert_close(q[:, 0], alt_q[:, 0])
    torch.testing.assert_close(h[:, 0], alt_h[:, 0])
    with pytest.raises(ValueError, match="silent"):
        Actor(Task(comm="broadcast"))


def test_velocity_head_shares_encoder_and_bounds_speed(actor):
    head = VelocityHead(actor.spatial, max_speed=0.15)
    assert head.spatial is actor.spatial
    g, w, wm, p, pm = scene()
    w[:, 1] = float("nan")
    g.requires_grad_()
    velocity = head(g, w, wm, p, pm)
    assert torch.isfinite(velocity).all()
    assert velocity.norm() <= 0.150001
    assert torch.count_nonzero(head(torch.zeros_like(g), w, wm, p, pm)) == 0
    velocity.sum().backward()
    assert torch.isfinite(g.grad).all()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in head.parameters())
    with pytest.raises(ValueError):
        VelocityHead(actor.spatial, max_speed=0.0)


def test_qmix_on_real_episodes_matches_tick_unroll_and_backpropagates(actor):
    task = Task(horizon=6)
    rows, _ = collect_batch(task, actor, [(0, 7, 0), (1, 8, 0)], 0.25)
    obs = torch.from_numpy(rows["obs"].copy())
    act = torch.from_numpy(rows["action"].copy()).long()
    full = actor(obs, act)
    h = None
    for i in range(task.horizon + 1):
        prev = act[:, i - 1] if i else torch.full_like(act[:, 0], 5)
        q, h = actor.tick(obs[:, i], prev, h)
        torch.testing.assert_close(q, full[:, i])
    learner = Learner(task, 3)
    learner.online["actor"] = actor.train()
    learner.target = copy.deepcopy(learner.online).eval().requires_grad_(False)
    learner.optim = torch.optim.Adam(learner.online.parameters(), lr=0.0005)
    before = learner.digest()
    result = learner.update(rows)
    assert result["grad_norm"] > 0
    assert learner.digest() != before
    for branch in [actor.spatial.walls, actor.spatial.peers]:
        assert all(p.grad is not None and p.grad.isfinite().all() for p in branch.parameters())
        assert branch.query.weight.grad.abs().sum() > 0
