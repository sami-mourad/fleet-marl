"""Seeded joint episodes. The policy only receives local observations and the configured message."""

from collections import deque
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from pogema import GridConfig, pogema_v0

MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


@dataclass(frozen=True)
class Task:
    agents: int = 4
    horizon: int = 24
    stage: int = 1
    comm: Literal["silent", "broadcast"] = "silent"
    radius: int = 2
    size: int = 9

    def __post_init__(self):
        if any(
            type(n) is not int
            for n in (self.agents, self.horizon, self.stage, self.radius, self.size)
        ):
            raise ValueError("integer task dimensions required")
        if (
            self.comm not in ("silent", "broadcast")
            or self.stage not in range(3)
            or not 1 <= self.horizon <= 4096
            or not 1 <= self.agents <= 40
            or not 1 <= self.radius <= 8
            or self.size != 9
        ):
            raise ValueError("unsupported task for the 9x9 simulator")

    @property
    def features(self):
        return 3 * (2 * self.radius + 1) ** 2 + 1  # keep message dimension fixed

    @property
    def state(self):
        return self.size**2 + self.agents * 5

    def dtype(self):
        h, a = self.horizon, self.agents
        return np.dtype(
            [
                ("episode", "<i8"),
                ("seed", "<i8"),
                ("version", "<i8"),
                ("order", "<i2", (a,)),
                ("obs", "<f4", (h + 1, a, self.features)),
                ("state", "<f4", (h + 1, self.state)),
                ("alive", "?", (h + 1, a)),
                ("action", "u1", (h, a)),
                ("reward", "<f4", (h,)),
                ("arrived", "?", (h, a)),
                ("valid", "?", (h,)),
                ("terminal", "?", (h,)),
                ("timeout", "?", (h,)),
                ("blocked", "?", (h, a)),
                ("bits", "<i4", (h,)),
            ]
        )


def layout(t, split):
    if split not in ("train", "val", "test"):
        raise ValueError("unknown scenario split")
    # All maps have a connected outer aisle. Geometry is held out, not merely the RNG.
    s = t.size
    board = np.zeros((s, s), dtype=int)
    if t.stage:
        board[1:-1, 2:-1:2] = 1
        board[{"train": 4, "val": 3, "test": 5}[split], :] = 0
        if t.stage == 2:
            board[1:-1, 1] = 1
            board[{"train": 2, "val": 5, "test": 6}[split], 1] = 0
    return board


def scenario(t, seed, split):
    board = layout(t, split)
    free = np.argwhere(board == 0)
    if len(free) < 2 * t.agents:
        raise ValueError("starts and goals must all be distinct")
    rng = np.random.default_rng(seed)
    xy = free[rng.choice(len(free), size=2 * t.agents, replace=False)]
    cfg = GridConfig(
        map=board.tolist(),
        num_agents=t.agents,
        agents_xy=xy[: t.agents].tolist(),
        targets_xy=xy[t.agents :].tolist(),
        obs_radius=t.radius,
        seed=seed,
        collision_system="block_both",
        on_target="finish",
        max_episode_steps=t.horizon,
    )
    if not np.array_equal(cfg.MOVES, MOVES):
        raise RuntimeError("POGEMA action order changed")
    return pogema_v0(grid_config=cfg), board


def expert(board, xy, goal):
    # Privileged teacher sees obstacles, ignores other agents. No claim of optimal MAPF.
    q = deque([(tuple(xy), 0)])
    seen = {tuple(xy)}
    while q:
        pos, first = q.popleft()
        if pos == tuple(goal):
            return first
        for a, delta in enumerate(MOVES[1:], 1):
            to = tuple(delta + pos)
            if to not in seen and min(to) >= 0 and max(to) < len(board) and not board[to]:
                seen.add(to)
                q.append((to, first or a))
    return 0


def channel(blocked, active, mode):
    # At t+1 each remaining agent hears the fraction of *other* active agents
    # whose move failed at t. One bit broadcast per active sender when >=2.
    if mode not in ("silent", "broadcast"):
        raise ValueError("unknown channel")
    n = int(active.sum())
    if mode == "silent" or n < 2:
        return np.zeros(len(active)), 0
    sent = (active & blocked).astype(int)
    return active * (sent.sum() - sent) / (n - 1), n


def collect(t, net, spec, algo, epsilon, split="train", teacher=False):
    """Backward-compatible scalar entry point for the M0 controls."""
    from .collector import collect_batch

    if (teacher and algo != "scripted") or (not teacher and algo != "qmix"):
        raise ValueError("expected scripted with teacher=True, or qmix")
    rows, times = collect_batch(t, net, [spec], epsilon, split, teacher=teacher)
    return rows[0], times


def check_specs(specs):
    if len(specs) == 0 or any(
        len(spec) != 3
        or any(
            isinstance(x, bool) or not isinstance(x, Integral) or not 0 <= int(x) < 2**63 - 1
            for x in spec
        )
        for spec in specs
    ):
        raise ValueError("expected non-negative episode, seed and behaviour version")
    if len({spec[0] for spec in specs}) != len(specs):
        raise ValueError("duplicate episode in collection")


def validate(t, rows, specs, split=None):
    """Validate complete episodes at admission. Replay draws may subsequently repeat."""
    check_specs(specs)
    if rows.dtype != t.dtype() or rows.shape != (len(specs),):
        raise ValueError("joint buffer schema")
    for row, spec in zip(rows, specs):
        length = int(row["valid"].sum())
        if not length:
            raise ValueError("empty episode")
        for key in (
            "obs",
            "state",
            "alive",
            "action",
            "reward",
            "arrived",
            "valid",
            "terminal",
            "timeout",
            "blocked",
            "bits",
        ):
            if row[key][length + (key in ("obs", "state", "alive")) :].any():
                raise ValueError(f"nonzero padding in {key}")
        obs, state = row["obs"][: length + 1], row["state"][: length + 1]
        if not (
            np.isfinite(state).all()
            and np.isfinite(obs).all()
            and ((obs >= 0) & (obs <= 1)).all()
            and ((obs[:, :, :-1] == 0) | (obs[:, :, :-1] == 1)).all()
        ):
            raise ValueError("invalid observation or state")
        n, a = t.size**2, t.agents
        board = state[:, :n]
        if not (
            (board == board[0]).all()
            and ((board == 0) | (board == 1)).all()
            and (split is None or np.array_equal(board[0], layout(t, split).ravel()))
        ):
            raise ValueError("map mismatch")
        coords = state[:, n:-a].reshape(length + 1, 2, a, 2)
        cells = np.rint(coords * t.size).astype(int)
        if not (
            (cells >= 0).all()
            and (cells < t.size).all()
            and np.array_equal(coords, (cells / t.size).astype("f4"))
            and (cells[:, 1] == cells[0, 1]).all()
            and not board[0].reshape(t.size, t.size)[cells[..., 0], cells[..., 1]].any()
        ):
            raise ValueError("invalid coordinates")
        action = row["action"][:length]
        alive = row["alive"][: length + 1]
        arr = row["arrived"][:length]
        if (action >= len(MOVES)).any():
            raise ValueError("action outside discrete space")
        delta = np.diff(cells[:, 0], axis=0)
        blocked = alive[:-1] & (action != 0) & ~(delta != 0).any(-1)
        if not (
            np.array_equal(delta, MOVES[action] * (~blocked[..., None]))
            and np.array_equal(row["blocked"][:length], blocked)
            and np.array_equal(alive, state[:, -a:])
            and np.array_equal(~alive, (cells[:, 0] == cells[:, 1]).all(-1))
        ):
            raise ValueError("inconsistent motion or retirement")
        if t.comm == "silent":
            if row["bits"].any() or obs[:, :, -1].any():
                raise ValueError("silent channel carried messages")
        else:
            if obs[0, :, -1].any():
                raise ValueError("initial message must be zero")
            for i in range(length):
                message, bits = channel(blocked[i], alive[i + 1], t.comm)
                if row["bits"][i] != bits or not np.array_equal(
                    obs[i + 1, :, -1], message.astype("f4")
                ):
                    raise ValueError("bad message or message age")
        ended = row["terminal"] | row["timeout"]
        if not (
            tuple(int(row[k]) for k in ("episode", "seed", "version")) == tuple(spec)
            and np.array_equal(row["order"], np.arange(a))
            and row["valid"][:length].all()
            and ended.sum() == 1
            and ended[length - 1]
            and bool(row["timeout"][length - 1]) == (length == t.horizon)
            and alive[0].all()
            and not (arr & ~alive[:-1]).any()
            and np.array_equal(alive[1:], alive[:-1] & ~arr)
            and np.array_equal(row["terminal"][:length], ~alive[1:].any(1))
            and np.array_equal(row["reward"][:length], arr.mean(1).astype("f4"))
            and not action[~alive[:-1]].any()
        ):
            raise ValueError("invalid episode, slot order or policy version")


def scores(rows):
    lengths = rows["valid"].sum(1)
    live = (rows["alive"][:, :-1] & rows["valid"][:, :, None]).sum()
    return {
        "csr": float(rows["terminal"].any(1).mean()),
        "isr": float(rows["arrived"].sum(1).mean()),
        "mean_length": float(lengths.mean()),
        "capped_cost": float(live / len(rows)),
        "blocked_per_decision": float(rows["blocked"].sum() / live),
        "bits_per_tick": float(rows["bits"].sum() / lengths.sum()),
    }
