"""Local relative geometry for the discrete actor and a continuous interface smoke test."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench.learner import WIDTH
from fleetbench.learner import Actor as RecurrentActor
from fleetbench.world import Task

KEY = 8


class RelativeAttention(nn.Module):
    """One goal-conditioned query over an unordered set of local relative points."""

    def __init__(self, enabled=True):
        super().__init__()
        self.register_buffer("enabled", torch.tensor(enabled, dtype=torch.bool))
        self.query = nn.Linear(2, KEY)
        self.project = nn.Sequential(nn.Linear(3, 2 * KEY), nn.Tanh())

    def forward(self, goal, xy, valid):
        # Mask before computing distances, so missing entries may hold NaN padding.
        keep = valid & self.enabled
        safe = xy.masked_fill(~keep.unsqueeze(-1), 0.0)
        features = torch.cat([safe, safe.square().sum(-1, keepdim=True)], -1)
        key, value = self.project(features).chunk(2, -1)
        query = self.query(goal).unsqueeze(-2)
        logits = (query * key).sum(-1) / math.sqrt(KEY)
        logits = logits.masked_fill(~keep, float("-inf"))
        # A zero-key, zero-value null option makes empty and all-missing sets well defined.
        scores = torch.cat([logits, torch.zeros_like(goal[..., :1])], -1)
        weight = scores.softmax(-1)[..., :-1]
        return (weight.unsqueeze(-1) * value).sum(-2)


class SpatialEncoder(nn.Module):
    """Last axes of goal, points and presence masks are [2], [N,2] and [N]."""

    def __init__(self, *, walls=True, peers=True):
        super().__init__()
        self.walls = RelativeAttention(walls)
        self.peers = RelativeAttention(peers)
        self.combine = nn.Sequential(nn.Linear(2 + 2 * KEY, WIDTH), nn.ReLU())

    def forward(self, goal, wall_xy, wall_valid, peer_xy, peer_valid):
        static = self.walls(goal, wall_xy, wall_valid)
        moving = self.peers(goal, peer_xy, peer_valid)
        return self.combine(torch.cat([goal, static, moving], -1))


class Actor(RecurrentActor):
    """Use local geometry plus the previous executed action in the QMIX GRU."""

    def __init__(self, task, *, walls=True, peers=True):
        if task.radius != 2 or task.comm != "silent":
            raise ValueError("spatial actor requires a silent radius-two observation")
        super().__init__(task)
        self.spatial = SpatialEncoder(walls=walls, peers=peers)
        self.encoder = nn.Linear(WIDTH + 8, WIDTH)
        axis = torch.linspace(-1.0, 1.0, steps=5)
        points = torch.cartesian_prod(axis, axis)
        self.register_buffer("points", points)
        self.register_buffer("off_center", points.ne(0).any(-1))

    def tokens(self, obs):
        """Local wall, occupancy and clipped target channels. No teammate IDs or messages."""
        goal = obs[..., 50:75] @ self.points
        walls = obs[..., :25] > 0.5
        peers = (obs[..., 25:50] > 0.5) & self.off_center
        return goal, self.points, walls, self.points, peers

    def _encode(self, obs, prev):
        context = self.spatial(*self.tokens(obs))
        return self.encoder(torch.cat([context, self.previous(prev)], -1)).relu()


class VelocityHead(nn.Module):
    """Forward-only demonstration with bounded velocity in normalized local coordinates."""

    def __init__(self, spatial, max_speed=1.0):
        super().__init__()
        if not math.isfinite(max_speed) or max_speed <= 0:
            raise ValueError("positive finite speed limit required")
        self.spatial = spatial
        self.max_speed = float(max_speed)
        self.velocity = nn.Linear(WIDTH, 2)

    def forward(self, goal, wall_xy, wall_valid, peer_xy, peer_valid):
        context = self.spatial(goal, wall_xy, wall_valid, peer_xy, peer_valid)
        raw = self.velocity(context).tanh()
        bounded = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return self.max_speed * bounded * goal.norm(dim=-1, keepdim=True).clamp_max(1.0)


@torch.no_grad()
def smoke():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        actor = Actor(Task()).eval()
        head = VelocityHead(actor.spatial, max_speed=0.5).eval()
        obs = torch.zeros(1, 76)
        obs[0, [7, 37, 39, 74]] = 1
        q, _ = actor.tick(obs, torch.tensor([5]))
        velocity = head(
            torch.tensor([[0.8, 0.7]]),
            torch.tensor([[[-0.45, 0.1]]]),
            torch.tensor([[True]]),
            torch.tensor([[[0.2, 0.63], [0.0, 0.0]]]),
            torch.tensor([[True, False]]),
        )
        return {
            "mode": "randomly initialized forward smoke",
            "shared_parameters": head.spatial is actor.spatial,
            "utilities": q[0].tolist(),
            "velocity": velocity[0].tolist(),
            "speed_limit": head.max_speed,
        }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(smoke(), allow_nan=False, indent=2))
