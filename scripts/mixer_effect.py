"""Partition the paired continuation gap into active mask, state and teammate terms."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.learner import GAMMA
from fleetbench.world import Task
from scripts import ablate, finish_probe

PARTS = ("gate", "state", "peers")


def inputs(model, rows):
    obs = torch.from_numpy(rows["obs"].copy())
    a = torch.from_numpy(rows["action"].copy()).long()
    state = torch.from_numpy(rows["state"][:, 1].copy())
    alive = torch.from_numpy(rows["alive"][:, 1].copy())
    best = model.actor(obs, a)[:, 1].argmax(-1).masked_fill(~alive, 0)
    utility = model.target["actor"](obs, a)[:, 1].gather(-1, best.unsqueeze(-1)).squeeze(-1)
    return alive, state, utility


@torch.no_grad()
def partition(t, model, pairs):
    w, f = [inputs(model, r) for r in pairs]
    # For the deactivated agent only, use its wait-branch utility in both inputs.
    # Its actual finish-branch utility is masked out and never contributes.
    f = (f[0], f[1], torch.where(f[0], f[2], w[2]))
    choices = (w, f)
    table = {}
    for g, s, u in itertools.product((0, 1), repeat=3):
        table[g, s, u] = model.target["mixer"](choices[s][1], choices[u][2], choices[g][0]).double()
    effects = {part: torch.zeros_like(table[0, 0, 0]) for part in PARTS}
    for order in itertools.permutations(range(3)):
        pos = [0, 0, 0]
        for i in order:
            before = table[tuple(pos)]
            pos[i] = 1
            effects[PARTS[i]] += (table[tuple(pos)] - before) * GAMMA / 6
    observed = [finish_probe.values(t, model, r)[2] for r in pairs]
    diff = GAMMA * (observed[1].astype(float) - observed[0])
    if not np.allclose(sum(effects.values()).numpy(), diff, atol=2e-6):
        raise ValueError("partition failed to reconstruct measured gap")
    return {k: v.tolist() for k, v in effects.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("replication", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=False)
    t = Task(horizon=1)
    subjects = finish_probe.starts(t, 256)
    paired = finish_probe.pairs(t, subjects)
    records.write(
        a.out / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "scenarios": subjects,
            "scripts": {
                **ablate.code_receipt(),
                "finish_probe.py": records.sha(Path(finish_probe.__file__)),
                "mixer_effect.py": records.sha(Path(__file__)),
            },
        },
    )
    results = {}
    for seed in range(10, 16):
        source = a.source if seed < 13 else a.replication
        learner, replay, first, last, _, _ = ablate.load(source, seed)
        for step in (512, 1200):
            if step == 1200:
                ablate.probe.restore(
                    source / f"progress-{seed}-1200/checkpoint.pt", first["plan"], learner, replay
                )
                if learner.digest() != last["digest"]:
                    raise ValueError("wrong actor")
            data = partition(t, learner, paired)
            print(seed, step, {k: round(np.mean(v), 4) for k, v in data.items()})
            results[f"{seed}-{step}"] = data
    records.write(a.out / "effects.json", results)
    records.write(a.out / "manifest.json", {"files": records.artifacts(a.out)})


if __name__ == "__main__":
    main()
