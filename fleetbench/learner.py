"""Shared recurrent utilities and monotone Double-Q learning from complete episodes."""

import copy
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .world import Task

WIDTH = 32
SYNC_EVERY = 50
GAMMA = 0.99
LR = 5e-4
MAX_NORM = 10.0
START = 5


class Actor(nn.Module):
    """One shared policy. Agent and environment dimensions are both batch axes."""

    def __init__(self, task: Task):
        super().__init__()
        self.previous = nn.Embedding(START + 1, 8)
        self.encoder = nn.Linear(task.features + 8, WIDTH)
        self.cell = nn.GRUCell(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, START)

    def _encode(self, obs, prev):
        return self.encoder(torch.cat((obs, self.previous(prev)), dim=-1)).relu()

    def tick(self, obs, prev, hidden=None):
        x = self._encode(obs, prev).reshape(-1, WIDTH)
        h = None if hidden is None else hidden.reshape(-1, WIDTH)
        h = self.cell(x, h).reshape(*obs.shape[:-1], WIDTH)
        return self.head(h), h

    def forward(self, obs, actions):
        # [batch, T+1, agents, features]. The first input never sees action 0.
        start = torch.full_like(actions[:, :1], START)
        prev = torch.cat((start, actions), dim=1)
        encoded = self._encode(obs, prev).unbind(1)
        hidden, history = None, []
        for x in encoded:
            hidden = self.cell(x.reshape(-1, WIDTH), hidden)
            history.append(hidden)
        h = torch.stack(history, dim=1).reshape(obs.size(0), obs.size(2), obs.size(1), WIDTH)
        return self.head(h.transpose(1, 2))


class Mixer(nn.Module):
    """The training state determines nonnegative mixing weights and free biases."""

    def __init__(self, task: Task):
        super().__init__()
        self.agents = task.agents
        self.weights = nn.Linear(task.state, (task.agents + 1) * WIDTH)
        self.bias = nn.Linear(task.state, WIDTH)
        self.value = nn.Sequential(nn.Linear(task.state, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))

    def forward(self, state, utility, alive):
        w = F.softplus(self.weights(state)).unflatten(-1, (self.agents + 1, WIDTH))
        q = (utility * alive).unsqueeze(-1)
        hidden = (q * w[..., :-1, :]).sum(-2) / math.sqrt(self.agents)
        hidden = F.elu(hidden + self.bias(state))
        mixed = (hidden * w[..., -1, :]).sum(-1) / math.sqrt(WIDTH)
        return mixed + self.value(state).squeeze(-1)


def td_target(reward, terminal, next_value):
    # External timeout still bootstraps from the recorded final observation.
    return reward + GAMMA * (~terminal) * next_value


def _hash_tree(digest, value):
    """Hash tensor content and structure, independent of storage IDs and device."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"tensor:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"{")
        for key in sorted(value):
            _hash_tree(digest, key)
            _hash_tree(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, (list, tuple)):
        digest.update(b"[")
        for child in value:
            _hash_tree(digest, child)
        digest.update(b"]")
    else:
        digest.update(json.dumps(value, allow_nan=False).encode() + b"\n")


def state_digest(state):
    digest = hashlib.sha256()
    _hash_tree(digest, state)
    return digest.hexdigest()


class Learner:
    def __init__(self, task: Task, seed: int, device="cpu"):
        self.task, self.device = task, torch.device(device)
        self.steps = 0
        # Seed only CPU initialisation. No stochastic layers, dropout or device draws.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.online = nn.ModuleDict({"actor": Actor(task), "mixer": Mixer(task)}).to(
                self.device
            )
        self.target = copy.deepcopy(self.online).eval().requires_grad_(False)
        self.optim = torch.optim.Adam(self.online.parameters(), lr=LR, foreach=False)

    @property
    def actor(self):
        return self.online["actor"]

    def state_dict(self):
        return {
            "steps": self.steps,
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optim": self.optim.state_dict(),
        }

    def load_state_dict(self, state):
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optim.load_state_dict(state["optim"])
        self.steps = state["steps"]

    def digest(self):
        return state_digest(self.state_dict())

    def update(self, rows: np.ndarray):
        """Apply one optimiser step to previously validated, possibly repeated episodes."""
        if rows.dtype != self.task.dtype() or rows.ndim != 1 or not len(rows):
            raise ValueError("expected a non-empty vector of complete joint episodes")
        ticks = int(rows["valid"].sum())
        if not ticks:
            raise ValueError("empty episode batch")

        # A structured array may have unaligned strides or read-only object store backing.
        def field(name, dtype=None):
            return torch.from_numpy(rows[name].copy()).to(device=self.device, dtype=dtype)

        obs, state, action = field("obs"), field("state"), field("action", torch.long)
        alive, valid = field("alive"), field("valid")
        q = self.actor(obs, action)
        chosen = q[:, :-1].gather(-1, action.unsqueeze(-1)).squeeze(-1)
        estimate = self.online["mixer"](state[:, :-1], chosen, alive[:, :-1])
        with torch.no_grad():
            best = q[:, 1:].argmax(-1).masked_fill(~alive[:, 1:], 0)
            target_q = self.target["actor"](obs, action)[:, 1:]
            future = target_q.gather(-1, best.unsqueeze(-1)).squeeze(-1)
            next_value = self.target["mixer"](state[:, 1:], future, alive[:, 1:])
            target = td_target(field("reward"), field("terminal"), next_value)

        loss = (F.smooth_l1_loss(estimate, target, reduction="none") * valid).sum() / ticks
        abs_td = ((estimate.detach() - target).abs() * valid).sum() / ticks
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            self.online.parameters(), MAX_NORM, error_if_nonfinite=True, foreach=False
        )
        stats = torch.stack([loss.detach(), abs_td, norm]).cpu().tolist()
        if not all(map(math.isfinite, stats)):
            raise FloatingPointError("nonfinite TD update")
        self.optim.step()
        self.steps += 1
        if self.steps % SYNC_EVERY == 0:
            self.target.load_state_dict(self.online.state_dict())
        # An accepted update includes device completion, even under lazy execution.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "xla":
            import torch_xla

            torch_xla.sync(wait=True)
        return {
            "step": self.steps,
            "loss": stats[0],
            "abs_td": stats[1],
            "grad_norm": stats[2],
            "sampled_ticks": ticks,
        }
