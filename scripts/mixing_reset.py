"""Inspect the same initial observations before either learned policy changes the path."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.learner import START
from scripts import (
    ablate,
    bay_eval,
    conflicts,
    mixing_cases,
    mixing_report,
    mixing_train,
    wall_policy,
)


def inputs(cases):
    obs = torch.zeros(len(cases), 4, 76)
    for i, case in enumerate(cases):
        env = conflicts._environment(case)
        try:
            local, _ = env.reset()
            obs[i, :, :75] = torch.as_tensor(np.asarray(local)).reshape(4, 75)
        finally:
            env.close()
    return obs


@torch.inference_mode()
def inspect_actor(actor, obs, traces):
    q, _ = actor.tick(obs, torch.full(obs.shape[:2], START, dtype=torch.long))
    invalid = wall_policy.walls(obs)
    proposed = q.argmax(-1)
    actions = wall_policy.select(q, invalid, "mask")
    if proposed.tolist() != [r["proposals"][0] for r in traces] or actions.tolist() != [
        r["trace"]["actions"][0] for r in traces
    ]:
        raise ValueError("opening action mismatch")
    # The same action-mean centering as the training hook. It is absent from actor.tick.
    chosen = q.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    centered = (chosen - q.mean(-1))[:, :2]
    changed = (proposed != actions)[:, :2]
    if ((centered < 0) & ~changed).any():
        raise ValueError("a legal maximum cannot lie below the five-action mean")
    return {
        "n": centered.numel(),
        "masked": int(changed.sum()),
        "legal_max_below_mean": int((centered < 0).sum()),
        "both_below_mean": int((centered < 0).all(-1).sum()),
        "mean_centered_max": round(float(centered.double().mean()), 6),
    }


def build(root):
    cases = mixing_cases.fixtures()
    obs = inputs(cases)
    results = []
    for arm in (*mixing_train.ARMS, "offset"):
        for seed in mixing_train.SEEDS:
            folder = f"{arm}-{seed}"
            dest = root / "scores" / folder
            if not records.verify(dest)["source_matches"]:
                raise ValueError("score source changed")
            for step in (mixing_train.FORK, mixing_train.END):
                actor = bay_eval.load(root / "fits" / folder, step)
                with (dest / f"{step}-mask.jsonl").open() as f:
                    traces = [r for r in map(json.loads, f) if r["family"] in mixing_cases.FAMILIES]
                if [r["id"] for r in traces] != [c.id for c in cases]:
                    raise ValueError("unexpected fixture order")
                results.append(
                    {"arm": arm, "seed": seed, "step": step, **inspect_actor(actor, obs, traces)}
                )
    return mixing_report.table(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    ablate.init()
    data = build(args.root)
    if args.build:
        with args.build.open("x") as output:
            output.write(data)
    elif data != (ROOT / "results/mixing-reset.csv").read_text():
        raise ValueError("opening utilities differ")
    print("Verified opening actions for all 36 checkpoints.")
