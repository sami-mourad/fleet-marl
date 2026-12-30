"""Static-only action handling in collection, deployment and the QMIX bootstrap."""

import math
from contextlib import ExitStack

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fleetbench.collector import _record
from fleetbench.learner import MAX_NORM, SYNC_EVERY, td_target
from fleetbench.world import MOVES, check_specs, validate
from scripts import bay_policy as bp

T = bp.TASK
RULES = ("raw", "wait", "mask")
ARMS = (*RULES, "bridge")
INDEX = torch.tensor(12 + MOVES[:, 0] * 5 + MOVES[:, 1], dtype=torch.long)


def walls(obs):
    invalid = obs.index_select(-1, INDEX).bool()
    invalid[..., 0] = False
    return invalid


def select(q, invalid, arm):
    if arm in ("mask", "bridge"):
        return q.masked_fill(invalid, -torch.inf).argmax(-1)
    proposal = q.argmax(-1)
    if arm == "raw":
        return proposal
    if arm != "wait":
        raise ValueError("unknown wall rule")
    return proposal.masked_fill(invalid.gather(-1, proposal.unsqueeze(-1)).squeeze(-1), 0)


def explore(draws, invalid, arm, auxiliary):
    """Keep the original RNG stream. Redistributing invalid draws uniformly is uniform."""
    if arm == "raw":
        return draws
    bad = invalid[np.arange(len(draws)), draws]
    result = draws.copy()
    if arm in ("wait", "bridge"):
        result[bad] = 0
    elif arm == "mask":
        for i in np.flatnonzero(bad):
            result[i] = auxiliary.choice(np.flatnonzero(~invalid[i]))
    else:
        raise ValueError("unknown wall rule")
    return result


@torch.no_grad()
def collect(actor, specs, eps, arm, split="train", cases=None):
    """Retain pre-filter greedy actions for diagnostics. Dispatch and store executed actions."""
    check_specs(specs)
    if arm not in ARMS or not 0 <= eps <= 1 or (cases is not None and len(cases) != len(specs)):
        raise ValueError("bad collection request")
    n = len(specs)
    rows = np.zeros(n, dtype=T.dtype())
    xy = np.zeros((n, 4, 2), int)
    prev = torch.full((n, 4), 5, dtype=torch.long)
    hidden = None
    worlds = []
    proposals = np.zeros_like(rows["action"])
    with ExitStack() as cleanup:
        for j, (eid, seed, version) in enumerate(specs):
            env, board = bp.world(seed, split, None if cases is None else cases[j])
            cleanup.callback(env.close)
            obs, _ = env.reset()
            r = rows[j]
            r["episode"], r["seed"], r["version"], r["order"] = eid, seed, version, np.arange(4)
            xy[j], _ = _record(T, r, 0, env, board, obs, np.ones(4, bool), 0)
            worlds.append(
                (
                    env,
                    board,
                    np.random.default_rng([seed, eid, 41]),
                    np.random.default_rng([seed, eid, 42]),
                )
            )
        for tick in range(24):
            alive = rows["alive"][:, tick]
            if not alive.any():
                break
            obs = torch.from_numpy(rows["obs"][:, tick].copy())
            q, hidden = actor.tick(obs, prev, hidden)
            if not q.isfinite().all() or not hidden.isfinite().all():
                raise FloatingPointError("nonfinite policy")
            invalid = walls(obs)
            proposals[:, tick] = np.where(alive, q.argmax(-1).numpy(), 0)
            actions = select(q, invalid, arm).numpy()
            mask = invalid.numpy()
            actions[~alive] = 0
            for j in np.flatnonzero(alive.any(-1)):
                env, board, rng, auxiliary = worlds[j]
                a = actions[j]
                if eps:
                    random = rng.random(4) < eps
                    if random.any():
                        draws = rng.integers(5, size=random.sum())
                        a[random] = explore(draws, mask[j, random], arm, auxiliary)
                        a[~alive[j]] = 0
                next_obs, rewards, done, trunc, _ = env.step(a.tolist())
                r = rows[j]
                newly = alive[j] & np.asarray(done)
                remaining = alive[j] & ~newly
                pos, _ = _record(T, r, tick + 1, env, board, next_obs, remaining, 0)
                r["valid"][tick] = True
                r["action"][tick] = a
                r["reward"][tick] = np.sum(rewards) / 4
                r["arrived"][tick] = newly
                r["terminal"][tick] = not remaining.any()
                r["timeout"][tick] = all(trunc)
                r["blocked"][tick] = alive[j] & (a != 0) & (xy[j] == pos).all(-1)
                xy[j] = pos
            prev = torch.as_tensor(actions, dtype=torch.long)
    if cases is not None or split != "train":
        validate(T, rows, specs, split if cases is None else None)
    if arm != "raw" and wall_moves(rows, rows["action"]).any():
        raise ValueError("invalid command reached the simulator")
    return rows, proposals


def wall_moves(rows, actions):
    cells = INDEX.numpy()[actions]
    hit = np.take_along_axis(rows["obs"][:, :-1], cells[..., None], -1)[..., 0]
    return (actions != 0) & (hit > 0.5)


def bootstrap(q, obs, alive, arm):
    """Choose on live next observations. A real time-limit state remains eligible."""
    return select(q, walls(obs), arm).masked_fill(~alive, 0)


def update(learner, rows: np.ndarray, arm):
    """Mirror Learner.update on CPU, substituting only the next action selector."""
    if learner.device.type != "cpu":
        raise ValueError("CPU experiment")
    if arm != "raw" and wall_moves(rows, rows["action"]).any():
        raise ValueError("replay contains unconverted wall action")
    if rows.dtype != learner.task.dtype() or rows.ndim != 1 or not len(rows):
        raise ValueError("expected a non-empty vector of complete joint episodes")
    ticks = int(rows["valid"].sum())
    if not ticks:
        raise ValueError("empty episode batch")

    # A structured array may have unaligned strides or read-only object store backing.
    def field(name, dtype=None):
        return torch.from_numpy(rows[name].copy()).to(device=learner.device, dtype=dtype)

    obs, state, action = field("obs"), field("state"), field("action", torch.long)
    alive, valid = field("alive"), field("valid")
    q = learner.actor(obs, action)
    chosen = q[:, :-1].gather(-1, action.unsqueeze(-1)).squeeze(-1)
    estimate = learner.online["mixer"](state[:, :-1], chosen, alive[:, :-1])
    with torch.no_grad():
        best = bootstrap(q[:, 1:], obs[:, 1:], alive[:, 1:], arm)
        target_q = learner.target["actor"](obs, action)[:, 1:]
        future = target_q.gather(-1, best.unsqueeze(-1)).squeeze(-1)
        next_value = learner.target["mixer"](state[:, 1:], future, alive[:, 1:])
        target = td_target(field("reward"), field("terminal"), next_value)

    loss = (F.smooth_l1_loss(estimate, target, reduction="none") * valid).sum() / ticks
    abs_td = ((estimate.detach() - target).abs() * valid).sum() / ticks
    learner.optim.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(
        learner.online.parameters(), MAX_NORM, error_if_nonfinite=True, foreach=False
    )
    stats = torch.stack([loss.detach(), abs_td, norm]).cpu().tolist()
    if not all(map(math.isfinite, stats)):
        raise FloatingPointError("nonfinite TD update")
    learner.optim.step()
    learner.steps += 1
    if learner.steps % SYNC_EVERY == 0:
        learner.target.load_state_dict(learner.online.state_dict())
    return {
        "step": learner.steps,
        "loss": stats[0],
        "abs_td": stats[1],
        "grad_norm": stats[2],
        "sampled_ticks": ticks,
    }
