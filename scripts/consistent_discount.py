"""Use the same discount in the shaping potential and the bootstrap on fixed control data."""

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
from scripts import ablate, collapse, tape_control
from scripts import qmix_probe as probe


def adjusted(task, rows, gamma):
    if not 0 <= gamma <= 1:
        raise ValueError("invalid discount")
    phi = probe.potential(task, rows)
    out = rows.copy()
    out["reward"] += (gamma * phi[:, 1:] - phi[:, :-1]) * rows["valid"]
    return out


def run(source, controls, out, seed, name):
    folder = out / f"{name}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model, pool, _, _, reference, _ = ablate.load(source, seed)
    tape = ablate.read_tape(controls, seed, ablate.Arm("tape"), model)
    actor = copy.deepcopy(model.actor).eval()
    factor = tape_control.FACTORS[name]
    gamma = probe.GAMMA * factor
    records.write(
        folder / "run.json",
        {
            "seed": seed,
            "name": name,
            "initial": model.digest(),
            "factor": factor,
            "potential_gamma": gamma,
            "experience": ablate.sha(tape),
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "scripts": {
                **ablate.code_receipt(),
                "consistent_discount.py": records.sha(Path(__file__)),
                "tape_control.py": records.sha(Path(tape_control.__file__)),
            },
        },
    )
    curve = {}
    with (
        (folder / "updates.jsonl").open("x") as log,
        (folder / "evaluations.jsonl").open("x") as scores,
    ):
        for i in range(len(tape) + 1):
            step = model.steps
            if step in ablate.SNAPS:
                actor.load_state_dict(model.actor.state_dict())
                entry = {"actor": probe.actor_hash(actor)}
                for group in ["val", "fresh"] if step in ablate.FRESH else ["val"]:
                    result = probe.evaluate(model.task, actor, seed, step, group, 100)
                    collapse.line(
                        scores, {"step": step, "group": group, "cases": result.pop("cases")}
                    )
                    entry[group] = result
                curve[step] = entry
            if step == 1200:
                break
            pool.append(tape[i], "recorded")
            ids = pool.sample(16)
            raw = pool.read(ids)
            if (
                ids.tolist() != reference[step + 1]["ids"]
                or ablate.sha(adjusted(model.task, raw, probe.GAMMA))
                != reference[step + 1]["consumed"]
            ):
                raise ValueError("unmatched experience")
            batch = adjusted(model.task, raw, gamma)
            handle = model.target["mixer"].register_forward_hook(lambda mod, args, v: v * factor)
            try:
                stats = model.update(batch)
            finally:
                handle.remove()
            collapse.line(
                log,
                {
                    "ids": ids.tolist(),
                    "raw": ablate.sha(raw),
                    "consumed": ablate.sha(batch),
                    **stats,
                },
            )
    torch.save(model.actor.state_dict(), folder / "actor.pt")
    records.write(
        folder / "result.json",
        {"seed": seed, "name": name, "curve": curve, "digest": model.digest()},
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    print(
        name,
        seed,
        [
            (s, r["val"]["all"], r["val"]["individuals"])
            for s, r in curve.items()
            if s in ablate.FRESH
        ],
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
            pool.submit(run, a.source, a.controls, a.out, s, n)
            for s in ablate.SEEDS
            for n in tape_control.FACTORS
        ]
        for job in jobs:
            job.result()
