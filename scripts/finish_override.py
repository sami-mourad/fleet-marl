"""Validation-only intervention when the local clipped goal is exactly one step away."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import online, records
from fleetbench.collector import collect_batch
from fleetbench.world import scores, validate
from scripts.deploy import load_actor
from scripts.route_drift import SEEDS, STEPS, TASK


class Finish:
    def __init__(self, actor):
        self.actor = actor
        self.requested = []
        self.previous = []

    def tick(self, obs, prev, hidden):
        q, h = self.actor.tick(obs, prev, hidden)
        if not torch.isfinite(q).all():
            raise ValueError("nonfinite actor")
        self.previous.append(prev.numpy().copy())
        self.requested.append(q.argmax(-1).numpy())
        # Radius-two projection clips distant targets to the edge, never to an adjacent cell.
        near = obs[..., [57, 67, 61, 63]]
        force = near.sum(-1) == 1
        action = near.argmax(-1) + 1
        return torch.where(force[..., None], torch.nn.functional.one_hot(action, 5).float(), q), h


def run(folder, step, seed, stream):
    model = Finish(load_actor(folder))
    ref = records.read(folder / "training.json")
    if ref["plan"]["arm"] != "progress" or ref["plan"]["seed"] != seed or ref["steps"] != step:
        raise ValueError("wrong actor")
    specs = [(j, 1000 + j, step) for j in range(100)]
    rows, _ = collect_batch(TASK, model, specs, 0, "val")
    validate(TASK, rows, specs, "val")
    n = len(model.requested)
    intended = np.stack(model.requested, axis=1)
    history = np.stack(model.previous, axis=1)
    active = rows["valid"][:, :n, None] & rows["alive"][:, :n]
    executed = rows["action"][:, :n]
    if not (history[:, 0] == 5).all() or not np.array_equal(history[:, 1:], executed[:, :-1]):
        raise ValueError("actor received the wrong action history")
    changed = (intended != executed) & active
    if not (rows["arrived"][:, :n] | rows["blocked"][:, :n])[changed].all():
        raise ValueError("override did not target the adjacent goal")
    gained = lost = 0
    for i, (r, original) in enumerate(zip(rows, ref["validation"]["cases"], strict=True)):
        if r["seed"] != original["seed"]:
            raise ValueError("unpaired scenario")
        outcome = online._outcome(r)
        gained += int(outcome["csr"] > original["csr"])
        lost += int(outcome["csr"] < original["csr"])
        stream.write(
            json.dumps(
                {
                    "step": step,
                    "seed": seed,
                    "scenario": int(r["seed"]),
                    "baseline": original,
                    "override": outcome,
                    "changed_indices": np.argwhere(changed[i]).tolist(),
                    "proposed": intended[i][changed[i]].tolist(),
                    "executed": executed[i][changed[i]].tolist(),
                }
            )
            + "\n"
        )
    return {
        "actor_sha256": ref["actor_sha256"],
        "teams": int(rows["terminal"].sum()),
        "arrivals": int(rows["arrived"].sum()),
        "changed": int(changed.sum()),
        "changed_arrivals": int(rows["arrived"][:, :n][changed].sum()),
        "team_gains": gained,
        "team_losses": lost,
        "scores": scores(rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extension", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with records.recording(a.out, TASK):
        result = {
            "split": "val",
            "scenarios": [1000, 1099],
            "checkpoints": {},
            "scripts": {
                name: records.sha(Path(__file__).with_name(name))
                for name in ("deploy.py", "route_drift.py", "finish_override.py")
            },
        }
        with (a.out / "cases.jsonl").open("x") as stream:
            for step in STEPS:
                for seed in SEEDS:
                    key = f"progress-{seed}-{step}"
                    result["checkpoints"][key] = run(a.extension / key, step, seed, stream)
        records.write(a.out / "summary.json", result)


if __name__ == "__main__":
    main()
