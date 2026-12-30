"""One forward across independent worlds per tick. No central features enter the actor."""

from contextlib import ExitStack
from time import perf_counter_ns

import numpy as np
import torch

from .world import channel, check_specs, expert, scenario, validate


def actor_hash(actor):
    from .learner import state_digest

    return state_digest(actor.state_dict())


def _record(t, row, i, env, board, obs, alive, message):
    xy = np.asarray(env.unwrapped.get_agents_xy()) - t.radius
    goals = np.asarray(env.unwrapped.get_targets_xy()) - t.radius
    row["state"][i] = np.concatenate(
        [board.ravel(), xy.ravel() / t.size, goals.ravel() / t.size, alive]
    )
    row["obs"][i, :, :-1] = np.asarray(obs).reshape(t.agents, -1)
    row["obs"][i, :, -1] = message
    row["alive"][i] = alive
    return xy, goals


@torch.no_grad()
def collect_batch(t, actor, specs, epsilon, split="train", *, teacher=False, recorded=None):
    """Complete episodes, independent exploration streams, no hidden state across resets."""
    check_specs(specs)
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon outside [0,1]")
    if sum((actor is not None, teacher, recorded is not None)) != 1:
        raise ValueError("choose exactly one source of actions")
    count = len(specs)
    rows = np.zeros(count, dtype=t.dtype())
    times = {"forward_ns": [], "step_ns": []}
    prev = torch.full((count, t.agents), 5, dtype=torch.long)
    hidden = None
    envs, boards, rngs, positions = [], [], [], []
    with ExitStack() as stack:
        for row, spec in zip(rows, specs):
            eid, seed, _version = map(int, spec)
            env, board = scenario(t, seed, split)
            stack.callback(env.close)
            envs.append(env)
            boards.append(board)
            rngs.append(np.random.default_rng([seed, eid, 41]))
            row["episode"], row["seed"], row["version"] = spec
            row["order"] = np.arange(t.agents)
            obs, _ = env.reset()
            positions.append(_record(t, row, 0, env, board, obs, np.ones(t.agents, bool), 0))
        for i in range(t.horizon):
            active = rows["alive"][:, i]
            live_worlds = np.flatnonzero(active.any(axis=1))
            if not len(live_worlds):
                break
            start = perf_counter_ns()
            if teacher:
                actions = np.array(
                    [
                        [expert(board, x, g) if a else 0 for x, g, a in zip(xy, goals, alive)]
                        for board, (xy, goals), alive in zip(boards, positions, active)
                    ]
                )
            elif recorded is not None:
                actions = recorded[:, i].copy()
            else:
                obs = torch.from_numpy(rows["obs"][:, i].copy())
                q, hidden = actor.tick(obs, prev, hidden)
                if q.shape != (count, t.agents, 5) or not (
                    q.isfinite().all() and hidden.isfinite().all()
                ):
                    raise ValueError("invalid policy output")
                actions = q.argmax(-1).numpy()
                for j in live_worlds:
                    explore = rngs[j].random(t.agents) < epsilon
                    actions[j, explore] = rngs[j].integers(5, size=explore.sum())
            actions[~active] = 0
            prev = torch.as_tensor(actions, dtype=torch.long)
            times["forward_ns"].append(perf_counter_ns() - start)
            for j in live_worlds:
                row, env, act, alive = rows[j], envs[j], actions[j], active[j]
                start = perf_counter_ns()
                obs, rewards, done, trunc, _ = env.step(act.tolist())
                times["step_ns"].append(perf_counter_ns() - start)
                xy, _ = positions[j]
                moved = (np.asarray(env.unwrapped.get_agents_xy()) - t.radius != xy).any(-1)
                blocked = alive & (act != 0) & ~moved
                newly = alive & np.asarray(done)
                remaining = alive & ~newly
                message, bits = channel(blocked, remaining, t.comm)
                row["action"][i], row["reward"][i] = act, np.sum(rewards) / t.agents
                row["arrived"][i], row["valid"][i] = newly, True
                row["terminal"][i], row["timeout"][i] = not remaining.any(), all(trunc)
                row["blocked"][i], row["bits"][i] = blocked, bits
                positions[j] = _record(t, row, i + 1, env, boards[j], obs, remaining, message)
    return rows, times


def audit(t, rows, specs, split="train"):
    """Verify observed consequences independently of the generating network."""
    validate(t, rows, specs, split)
    restored, _ = collect_batch(t, None, specs, 0, split, recorded=rows["action"])
    if rows.tobytes() != restored.tobytes():
        raise ValueError("seed and executed actions do not reproduce the recorded transitions")
