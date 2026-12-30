"""One-update intervention on the shaped QMIX continuation estimate only."""

import math
from contextlib import contextmanager

import numpy as np
import torch

from fleetbench.world import layout
from scripts.qmix_probe import potential


@contextmanager
def clip_bootstrap(learner, raw_rows, scale=1.0):
    """Bound the target mixer for one update on the same ordered training episodes.

    Q_shaped + scale * Phi estimates the remaining discounted arrival fraction.
    Each currently active agent can arrive at most once. Thus the task-value
    interval is [0, next_alive / initial_agents], even at an external cutoff.
    Violation rates and mean excesses use all valid nonterminal transitions as
    denominator. With no such transitions the counts and rates are zero.
    """
    task = learner.task
    if (
        not math.isfinite(scale)
        or raw_rows.dtype != task.dtype()
        or raw_rows.ndim != 1
        or len(raw_rows) == 0
    ):
        raise ValueError("expected a finite potential scale and raw training episodes")
    board = raw_rows["state"][:, 0, : task.size**2]
    if not np.all(board == layout(task, "train").ravel()):
        raise ValueError("potential requires the training geometry")

    phi = float(scale) * potential(task, raw_rows)[:, 1:]
    eligible = raw_rows["valid"] & ~raw_rows["terminal"]
    n = int(eligible.sum())
    metrics = {}

    def bound(_module, inputs, value):
        if metrics:
            raise RuntimeError("expected a single target mixer call")
        state, _, alive = inputs
        if (
            tuple(value.shape) != eligible.shape
            or not np.array_equal(state.detach().cpu().numpy(), raw_rows["state"][:, 1:])
            or not np.array_equal(alive.detach().cpu().numpy(), raw_rows["alive"][:, 1:])
        ):
            raise ValueError("target mixer received different replay rows")
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite target mixer output")
        use = torch.as_tensor(eligible, device=value.device)
        lower = -torch.as_tensor(phi, dtype=value.dtype, device=value.device)
        upper = lower + alive.to(value.dtype).mean(-1)
        low, high = use & (value < lower), use & (value > upper)
        below, above = int(low.sum()), int(high.sum())
        metrics.update(
            bootstrap_ticks=n,
            timeout_ticks=int((eligible & raw_rows["timeout"]).sum()),
            lower_count=below,
            upper_count=above,
            lower_rate=below / max(1, n),
            upper_rate=above / max(1, n),
            lower_excess=float((lower - value)[low].sum()) / max(1, n),
            upper_excess=float((value - upper)[high].sum()) / max(1, n),
        )
        # Preserve the exact floating-point values wherever clipping is unnecessary.
        return torch.where(low, lower, torch.where(high, upper, value))

    handle = learner.target["mixer"].register_forward_hook(bound)
    try:
        yield metrics
        if not metrics:
            raise RuntimeError("expected one target mixer call")
    finally:
        handle.remove()
