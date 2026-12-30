"""Post-screen checks: shaping from initialization and post-fork learning controls."""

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
from fleetbench.learner import LR
from scripts import ablate as lab
from scripts import collapse
from scripts import qmix_probe as probe

SCRATCH = {"plain": 0.0, "weaker": 0.5, "original": 1.0, "stronger": 2.0}
FORKS = ("continue", "tenth_lr", "immediate")
SEEDS = (10, 11, 12, 13, 14, 15)
CHECKS = (240, 360, 480, 512, 600, 720, 960, 1200)


def update(model, raw, name):
    """Set only the continuation term to zero in the myopic control."""
    scale = SCRATCH.get(name, 1.0)
    batch = lab.reward(model.task, raw, scale)
    if name != "immediate":
        return model.update(batch)
    handle = model.target["mixer"].register_forward_hook(
        lambda module, args, result: torch.zeros_like(result)
    )
    try:
        return model.update(batch)
    finally:
        handle.remove()


def run(source, out, seed, name):
    folder = out / f"{name}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    t = probe.Task()
    if name in SCRATCH:
        model = probe.make_learner(t, seed, "cpu", "progress")
        pool = probe.Replay(t, seed, 15, 4)
    else:
        model, pool, _, _, _, _ = lab.load(source, seed)
    initial = model.digest()
    if name == "tenth_lr":
        for group in model.optim.param_groups:
            group["lr"] = LR / 10
    first = model.steps
    records.write(
        folder / "run.json",
        {
            "source": records.source_hashes(),
            "scripts": {**lab.code_receipt(), "stability.py": records.sha(Path(__file__))},
            "plan_sha256": records.sha(ROOT / "docs/stability-plan.md"),
            "machine": records.machine(),
            "versions": records.packages(),
            "seed": seed,
            "name": name,
            "initial": initial,
            "start": first,
            "lr": model.optim.param_groups[0]["lr"],
            "scale": SCRATCH.get(name, 1.0),
            "bootstrap": name != "immediate",
        },
    )
    actor = copy.deepcopy(model.actor).eval()
    curve = {}
    with (
        (folder / "updates.jsonl").open("x") as log,
        (folder / "evaluations.jsonl").open("x") as scores,
    ):
        while True:
            actor.load_state_dict(model.actor.state_dict())
            policy = probe.actor_hash(actor)
            if model.steps in CHECKS:
                step = model.steps
                item = {"actor": policy, "digest": model.digest(), "ticks": pool.ticks}
                if name in ("plain", "original", "continue") and step in (512, 1200):
                    ref = source / f"{'base' if name == 'plain' else 'progress'}-{seed}-{step}"
                    if (
                        not records.verify(ref)["source_matches"]
                        or item["digest"] != records.read(ref / "training.json")["digest"]
                    ):
                        raise ValueError("baseline weights failed to reproduce")
                for group in ["val", "fresh"] if step in lab.FRESH else ["val"]:
                    result = probe.evaluate(t, actor, seed, step, group, 100)
                    collapse.line(
                        scores, {"step": step, "group": group, "cases": result.pop("cases")}
                    )
                    item[group] = result
                curve[step] = item
                if step == lab.STOP:
                    break
            warm = pool.count < 15
            keys = pool.expected(pool.count, 1 if warm else 4)
            eps = max(0.05, 1 - pool.ticks / 10000)
            rows, _ = probe.collect_batch(t, actor, keys, eps)
            for row in rows:
                pool.append(row, policy)
                if not warm:
                    ids = pool.sample(16)
                    raw = pool.read(ids)
                    stats = update(model, raw, name)
                    collapse.line(
                        log,
                        {
                            "ids": ids.tolist(),
                            "raw": lab.sha(raw),
                            "epsilon": eps,
                            "train_ticks": pool.ticks,
                            **stats,
                        },
                    )
    torch.save(model.actor.state_dict(), folder / "actor.pt")
    records.write(folder / "result.json", {"name": name, "seed": seed, "curve": curve})
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    print(
        name,
        seed,
        [(s, v["val"]["all"], v["val"]["individuals"]) for s, v in curve.items() if s in lab.FRESH],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", choices=[*SCRATCH, *FORKS], nargs="+", required=True)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS[:3]))
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=lab.init
    ) as pool:
        jobs = [
            pool.submit(run, args.source, args.out, s, n) for n in args.arms for s in args.seeds
        ]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    main()
