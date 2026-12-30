"""Controlled policy inputs for passing-bay experiments on the pinned CPU simulator."""

import copy
import math
from contextlib import ExitStack

import numpy as np
import torch
from torch import nn

from fleetbench.collector import _record
from fleetbench.learner import WIDTH, Actor
from fleetbench.world import MOVES, Task, check_specs, scenario, validate
from scripts import conflicts
from scripts import qmix_probe as p
from scripts.retirement import install
from scripts.spatial import KEY, RelativeAttention

TASK = Task()
ARMS = {
    "plain": ("raw", False),
    "attention": ("attention", False),
    "radio": ("raw", True),
    "both": ("attention", True),
    "pool": ("pool", False),
    "pool_radio": ("pool", True),
}
AXES = MOVES[1:]
OFFSETS = np.array(list(np.ndindex(5, 5))) - 2
DIRECTIONS = AXES[(OFFSETS @ AXES.T).argmax(-1)]


def signal(obs, xy, alive):
    """Associate a sender with a visible offset. Only its two-bit heading is transmitted."""
    heading = DIRECTIONS[obs[..., 50:75].argmax(-1)]
    delta = xy[..., None, :, :] - xy[..., :, None, :]
    ray = heading[..., :, None, :]
    ahead = (delta == ray).all(-1) | (delta == 2 * ray).all(-1)
    approaching = (heading[..., None, :, :] == -ray).all(-1)
    # Gate by actual local occupancy even if the sensor model changes.
    index = np.clip(12 + 5 * delta[..., 0] + delta[..., 1], 0, 24)
    seen = np.take_along_axis(obs[..., 25:50], index, axis=-1) > 0.5
    return alive & (alive[..., None, :] & seen & ahead & approaching).any(-1)


def messages(rows):
    xy = np.rint(rows["state"][..., 81:89] * 9).astype(int).reshape(*rows["alive"].shape, 2)
    return signal(rows["obs"], xy, rows["alive"])


def payload(rows):
    n = rows["alive"][:, :-1].sum(-1)
    return int((2 * n * (n >= 2) * rows["valid"]).sum())


class ContextActor(Actor):
    """Goal-conditioned set pooling, added to the unchanged local GRU input."""

    def __init__(self, mode):
        if mode not in ("attention", "pool"):
            raise ValueError("expected attention or pool")
        super().__init__(TASK)
        self.mode = mode
        self.register_buffer("points", torch.tensor(OFFSETS, dtype=torch.float32) / 2)
        self.register_buffer("other", self.points.ne(0).any(-1))
        self.walls = RelativeAttention()
        self.peers = RelativeAttention()
        self.readout = nn.Linear(2 * KEY, WIDTH, bias=False)
        nn.init.zeros_(self.readout.weight)

    def context(self, module, goal, visible):
        # Project only 25 distinct points, then broadcast across full replay sequences.
        pts = torch.cat((self.points, self.points.square().sum(-1, keepdim=True)), -1)
        key, value = module.project(pts).chunk(2, -1)
        logits = (module.query(goal) @ key.T) / math.sqrt(KEY)
        valid = visible & module.enabled
        if self.mode == "pool":
            # Same parameters and learned set-vs-null gate, equal weight within the set.
            logits = (
                (logits * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
            ).expand_as(logits)
        scores = logits.masked_fill(~valid, -torch.inf)
        weights = torch.cat((scores, torch.zeros_like(scores[..., :1])), -1).softmax(-1)
        return weights[..., :-1] @ value

    def _encode(self, obs, prev):
        goal = obs[..., 50:75] @ self.points
        walls = self.context(self.walls, goal, obs[..., :25] > 0.5)
        peers = self.context(self.peers, goal, (obs[..., 25:50] > 0.5) & self.other)
        return super()._encode(obs, prev) + self.readout(torch.cat((walls, peers), -1))


def actor_for(arm, seed):
    mode, _ = ARMS[arm]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Actor(TASK) if mode == "raw" else ContextActor(mode)


def learner(arm, seed):
    model = p.make_learner(TASK, seed, "cpu", "progress")
    actor = actor_for(arm, seed)
    for key, param in model.actor.state_dict().items():
        if not torch.equal(param, actor.state_dict()[key]):
            raise ValueError("unmatched base initialization")
    model.online["actor"] = actor
    model.target = copy.deepcopy(model.online).eval().requires_grad_(False)
    install(model, "anchor")
    return model


def augment(rows, radio):
    """Recreate synchronous messages for all states, including external cutoffs."""
    batch = p.train_batch(TASK, rows, "progress")
    if radio:
        batch["obs"][..., -1] = messages(rows)
    return batch


def world(seed, split, case):
    if case is None:
        return scenario(TASK, seed, split)
    board = np.ones((9, 9), int)
    for cell in case.free:
        board[cell] = 0
    return conflicts._environment(case), board


@torch.no_grad()
def collect(actor, specs, eps, radio, split="train", cases=None):
    """Store raw silent observations. Recompute the same messages from each replay frame."""
    check_specs(specs)
    if not 0 <= eps <= 1 or (cases is not None and len(cases) != len(specs)):
        raise ValueError("bad collection request")
    if not radio and cases is None:
        return p.collect_batch(TASK, actor, specs, eps, split)[0]
    n = len(specs)
    rows = np.zeros(n, dtype=TASK.dtype())
    xy = np.zeros((n, 4, 2), int)
    prev = torch.full((n, 4), 5, dtype=torch.long)
    hidden = None
    worlds = []
    online = np.zeros((n, 24, 4), bool)
    with ExitStack() as cleanup:
        for j, (eid, seed, version) in enumerate(specs):
            env, board = world(seed, split, None if cases is None else cases[j])
            cleanup.callback(env.close)
            obs, _ = env.reset()
            r = rows[j]
            r["episode"], r["seed"], r["version"], r["order"] = eid, seed, version, np.arange(4)
            xy[j], _ = _record(TASK, r, 0, env, board, obs, np.ones(4, bool), 0)
            worlds.append((env, board, np.random.default_rng([seed, eid, 41])))
        for tick in range(24):
            alive = rows["alive"][:, tick]
            if not alive.any():
                break
            obs = rows["obs"][:, tick].copy()
            if radio:
                online[:, tick] = signal(obs, xy, alive)
                obs[..., -1] = online[:, tick]
            q, hidden = actor.tick(torch.from_numpy(obs), prev, hidden)
            if not q.isfinite().all() or not hidden.isfinite().all():
                raise FloatingPointError("nonfinite policy")
            actions = q.argmax(-1).numpy()
            for j in np.flatnonzero(alive.any(-1)):
                env, board, rng = worlds[j]
                a = actions[j]
                explore = rng.random(4) < eps
                a[explore] = rng.integers(5, size=explore.sum())
                a[~alive[j]] = 0
                next_obs, rewards, done, trunc, _ = env.step(a.tolist())
                r = rows[j]
                newly = alive[j] & np.asarray(done)
                remaining = alive[j] & ~newly
                pos, _ = _record(TASK, r, tick + 1, env, board, next_obs, remaining, 0)
                r["valid"][tick] = True
                r["action"][tick] = a
                r["reward"][tick] = np.sum(rewards) / 4
                r["arrived"][tick] = newly
                r["terminal"][tick] = not remaining.any()
                r["timeout"][tick] = all(trunc)
                r["blocked"][tick] = alive[j] & (a != 0) & (xy[j] == pos).all(-1)
                xy[j] = pos
            prev = torch.as_tensor(actions, dtype=torch.long)
    if radio and not np.array_equal(online, messages(rows)[:, :-1]):
        raise ValueError("message reconstruction changed")
    if cases is not None:
        validate(TASK, rows, specs)
    return rows
