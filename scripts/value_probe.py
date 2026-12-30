"""Frozen-history diagnostics for the progress-shaped learner. No rollout or update."""

import numpy as np
import torch

from fleetbench.learner import GAMMA, td_target
from fleetbench.world import MOVES, layout
from scripts.qmix_probe import distances, potential


def _alignment(task, rows, active, utilities):
    """Which actions shorten a static shortest path? Ignore other agents' occupancy."""
    n, a = task.size, task.agents
    state = rows["state"][:, :-1, n * n : -a]
    coords = np.rint(state * n).astype(int).reshape(*active.shape[:2], 2, a, 2)
    xy = coords[:, :, 0][active]
    goal = coords[:, :, 1][active]
    tries = xy[:, None] + MOVES
    inside = ((tries >= 0) & (tries < n)).all(-1)
    flat = np.clip(tries[..., 0] * n + tries[..., 1], 0, n * n - 1)
    after = distances(task)[flat, (goal[:, 0] * n + goal[:, 1])[:, None]]
    legal = inside & (after < 999)
    closer = legal & (after < after[:, :1])
    farther = legal & (after > after[:, :1])
    if not closer.any(1).all():
        raise ValueError("Active training positions must admit a shortest-path action")
    greedy = utilities.argmax(-1)
    chosen = np.arange(len(greedy)), greedy
    best_toward = np.where(closer, utilities, -np.inf).max(-1)
    best_other = np.where(~closer, utilities, -np.inf).max(-1)
    top = np.sort(utilities, axis=-1)[:, -2:]
    return {
        "utility_gap": float((top[:, 1] - top[:, 0]).mean()),
        "toward_utility_advantage": float((best_toward - best_other).mean()),
        "greedy_toward_fraction": float(closer[chosen].mean()),
        "greedy_away_fraction": float(farther[chosen].mean()),
        "greedy_static_invalid_fraction": float((~legal[chosen]).mean()),
        "greedy_wait_fraction": float((greedy == 0).mean()),
        "greedy_logged_agreement": float((greedy == rows["action"][active]).mean()),
    }


def _values(prefix, q, phi, alive):
    # Shaping telescopes. With continued play at timeouts, Q' + Phi is an
    # expected discounted arrival fraction, bounded by the remaining agents.
    original = q + phi
    return {
        f"{prefix}_mean": float(q.mean()) if len(q) else None,
        f"{prefix}_p95": float(np.percentile(q, 95)) if len(q) else None,
        f"{prefix}_unshaped_mean": float(original.mean()) if len(q) else None,
        f"{prefix}_above_bound_fraction": float((original > alive + 1e-6).mean())
        if len(q)
        else None,
        f"{prefix}_below_bound_fraction": float((original < -1e-6).mean()) if len(q) else None,
    }


@torch.no_grad()
def fixed_probe(learner, rows, scale=1.0):
    """Read raw training episodes and reapply scaled progress shaping once.

    Action metrics use active pre-step agents on the logged histories.
    Q_taken and TD metrics include every valid step. Next-state summaries
    compare both mixers on the same online-greedy joint actions, excluding
    true terminals but including timeouts. Empty next-state metrics are null.
    """
    task = learner.task
    if rows.dtype != task.dtype() or rows.ndim != 1 or not len(rows):
        raise ValueError("Expected raw joint training rows")
    valid = rows["valid"]
    active = valid[..., None] & rows["alive"][:, :-1]
    if not active.any() or not (
        (rows["state"][:, :-1, : task.size**2][valid] == layout(task, "train").ravel()).all()
        and np.allclose(rows["reward"][valid], rows["arrived"][valid].mean(-1))
    ):
        raise ValueError("Expected nonempty, unshaped training episodes")
    bootstrap = valid & ~rows["terminal"]
    if not np.isfinite(scale):
        raise ValueError("Nonfinite shaping scale")
    phi = float(scale) * potential(task, rows)
    shaped = rows.copy()
    shaped["reward"] += (GAMMA * phi[:, 1:] - phi[:, :-1]) * valid

    def tensor(name, dtype=None):
        return torch.from_numpy(shaped[name].copy()).to(device=learner.device, dtype=dtype)

    obs, state, actions = tensor("obs"), tensor("state"), tensor("action", torch.long)
    alive = tensor("alive")
    q = learner.actor(obs, actions)
    target = learner.target["actor"](obs, actions)
    chosen = q[:, :-1].gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    taken = learner.online["mixer"](state[:, :-1], chosen, alive[:, :-1])
    best = q[:, 1:].argmax(-1).masked_fill(~alive[:, 1:], 0)

    def future(net, utilities):
        selected = utilities[:, 1:].gather(-1, best.unsqueeze(-1)).squeeze(-1)
        return net["mixer"](state[:, 1:], selected, alive[:, 1:])

    online_next = future(learner.online, q)
    target_next = future(learner.target, target)
    y = td_target(tensor("reward"), tensor("terminal"), target_next)
    delta = (taken - y).cpu().numpy()[valid]
    utilities = q[:, :-1].cpu().numpy()[active]
    online = online_next.cpu().numpy()[bootstrap]
    delayed = target_next.cpu().numpy()[bootstrap]
    if not all(np.isfinite(x).all() for x in (utilities, delta, online, delayed)):
        raise FloatingPointError("Nonfinite network prediction")
    remaining = rows["alive"].mean(-1)
    next_args = phi[:, 1:][bootstrap], remaining[:, 1:][bootstrap]
    return {
        "valid_ticks": int(valid.sum()),
        "bootstrap_ticks": int(bootstrap.sum()),
        "active_decisions": int(active.sum()),
        "abs_td": float(np.abs(delta).mean()),
        "signed_td_estimate_minus_target": float(delta.mean()),
        "q_disagreement_mae": float(np.abs(online - delayed).mean()) if len(online) else None,
        **_alignment(task, rows, active, utilities),
        **_values(
            "q_taken", taken.cpu().numpy()[valid], phi[:, :-1][valid], remaining[:, :-1][valid]
        ),
        **_values("q_next_online", online, *next_args),
        **_values("q_next_target", delayed, *next_args),
    }
