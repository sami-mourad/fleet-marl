"""Local retirement-aware parameterizations for the original shaped QMIX loss."""

from dataclasses import dataclass

import torch
from torch import nn

from fleetbench.learner import GAMMA, LR
from fleetbench.world import layout
from scripts import qmix_probe as probe
from scripts.center import center


@dataclass(frozen=True)
class Variant:
    prior: str = "shortest"
    scale: float = 0.02
    centered: bool = True
    restart_adam: bool = True


ARMS = {
    "control": Variant("none", 1.0, False, False),
    "reset": Variant("none", 1.0, False),
    "scale": Variant("none"),
    "phi": Variant("potential"),
    "count": Variant("active"),
    "raw": Variant(centered=False),
    "keep": Variant(restart_adam=False),
    "anchor": Variant(),
}


class ResidualMixer(nn.Module):
    """Training-only prior and a positive multiple of the complete monotone mixer."""

    def __init__(self, task, mixer, variant):
        super().__init__()
        self.model = mixer
        self.variant = variant
        self.size, self.agents = task.size, task.agents
        if variant.prior not in {"none", "potential", "active", "shortest"} or not (
            0 < variant.scale <= 1
        ):
            raise ValueError("invalid mixer configuration")
        self.register_buffer("board", torch.tensor(layout(task, "train").ravel()).float())
        self.register_buffer("distance", torch.tensor(probe.distances(task)).float())

    def prior(self, state, alive):
        n = self.size
        if self.variant.prior == "none":
            return state.new_zeros(alive.shape[:-1])
        # Padded states have no live agent. Never use training distances on unseen maps.
        if ((state[..., : n * n] != self.board).any(-1) & alive.any(-1)).any():
            raise ValueError("retirement mixer requires training layout")
        xy = state[..., n * n : -self.agents].reshape(*alive.shape[:-1], 2, self.agents, 2)
        cells = torch.round(xy * n).long()
        flat = cells[..., 0] * n + cells[..., 1]
        d = self.distance[flat[..., 0, :], flat[..., 1, :]]
        if (((d == 0) | (d >= 999)) & alive).any():
            raise ValueError("active slot has no valid remaining path")
        value = 0.5 * d  # minus the exact potential
        if self.variant.prior == "active":
            value = value + 1
        if self.variant.prior == "shortest":
            # An adjacent goal can pay on this tick, with exponent zero.
            value = value + GAMMA ** (d - 1)
        return (value * alive).mean(-1)

    def forward(self, state, utility, alive):
        residual = self.model(state, utility, alive)
        return alive.any(-1) * (self.prior(state, alive) + self.variant.scale * residual)


def install(model, arm):
    """Preserve online and delayed parameters, including their existing lag at a fork."""
    config = ARMS[arm]
    if isinstance(model.online["mixer"], ResidualMixer):
        raise TypeError("mixer already installed")
    if arm not in ("control", "reset"):
        for net in (model.online, model.target):
            old = net["mixer"]
            net["mixer"] = (
                ResidualMixer(model.task, old, config).to(model.device).train(old.training)
            )
            if config.centered:
                # Only replay forward() is transformed. tick() remains the local actor.
                net["actor"].register_forward_hook(center)
    if config.restart_adam:
        model.optim = torch.optim.Adam(model.online.parameters(), lr=LR, foreach=False)
