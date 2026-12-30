"""Isolate bootstrap strength on the exact recorded continuation of the control."""

import argparse
import copy
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from scripts import ablate, collapse
from scripts import qmix_probe as probe

FACTORS = {"zero": 0.0, "half": 0.5}


def fit(source, controls, out, seed, name):
    folder = out / f"{name}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model, pool, first, _, ref, _ = ablate.load(source, seed)
    tape = ablate.read_tape(controls, seed, ablate.Arm("tape"), model)
    fixed = pool.read(list(range(pool.count - ablate.CAP, pool.count, 8)))
    actor = copy.deepcopy(model.actor).eval()
    factor = FACTORS[name]
    records.write(
        folder / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "scripts": {**ablate.code_receipt(), "tape_control.py": records.sha(Path(__file__))},
            "initial": model.digest(),
            "versions": records.packages(),
            "seed": seed,
            "name": name,
            "factor": factor,
            "experience": ablate.sha(tape),
            "plan": first["plan"],
        },
    )
    curve = {}
    with (
        (folder / "updates.jsonl").open("x") as log,
        (folder / "evaluations.jsonl").open("x") as scores,
    ):
        curve[512] = ablate.assess(model, actor, fixed, 512, scores, 1)
        for row in tape:
            pool.append(row, "recorded")
            ids = pool.sample(16)
            batch = probe.train_batch(model.task, pool.read(ids), "progress")
            base = ref[model.steps + 1]
            if ids.tolist() != base["ids"] or ablate.sha(batch) != base["consumed"]:
                raise ValueError("unmatched training inputs")
            handle = model.target["mixer"].register_forward_hook(lambda m, a, v: factor * v)
            try:
                stats = model.update(batch)
            finally:
                handle.remove()
            collapse.line(log, {"ids": ids.tolist(), "consumed": base["consumed"], **stats})
            if model.steps in ablate.SNAPS:
                # Probe values always use the original one-step Bellman convention.
                curve[model.steps] = ablate.assess(model, actor, fixed, model.steps, scores, 1)
    torch.save(model.actor.state_dict(), folder / "actor.pt")
    records.write(
        folder / "result.json",
        {"seed": seed, "name": name, "curve": curve, "digest": model.digest()},
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    print(
        name,
        seed,
        [(step, v["val"]["teams"], v["val"]["arrivals"]) for step, v in curve.items()],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("controls", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    a = p.parse_args()
    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as pool:
        jobs = [
            pool.submit(fit, a.source, a.controls, a.out, s, n)
            for n in FACTORS
            for s in ablate.SEEDS
        ]
        for j in jobs:
            j.result()
