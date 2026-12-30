"""Paired from-scratch CPU training under four static wall conventions."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from scripts import ablate, bay_practice, bay_train, collapse
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts import wall_policy as wp

SEEDS = bay_train.SEEDS
FORK, END = 2400, bay_practice.END
PLAN = ROOT / "docs/wall-plan.md"


def hashes():
    return {
        **bay_practice.hashes(),
        "wall_policy.py": records.sha(Path(wp.__file__)),
        "wall_train.py": records.sha(Path(__file__)),
    }


def config(arm, seed):
    if arm not in wp.ARMS or seed not in SEEDS:
        raise ValueError("unknown run")
    return dict(bay_train.config("plain", seed), rule=arm, mixed_after=FORK, updates=END)


def fit(root, arm, seed):
    folder = root / "fits" / f"{arm}-{seed}"
    plan = config(arm, seed)
    model = bp.learner("plain", seed)
    actor = bp.actor_for("plain", seed).eval()
    pool = p.Replay(bp.TASK, seed, 15, 4)
    folder.mkdir(parents=True, exist_ok=False)
    records.write(
        folder / "run.json",
        {
            "plan": plan,
            "scripts": hashes(),
            "source": records.source_hashes(),
            "initial": model.digest(),
            "machine": records.machine(),
            "versions": records.packages(),
            "plan_sha256": records.sha(PLAN),
        },
    )
    started = perf_counter()
    snapshots = {}
    with (folder / "updates.jsonl").open("x") as log:
        while model.steps < END:
            mixed = model.steps >= FORK
            if model.steps == FORK:
                bay_practice.extend_mixer(model)
                if model.digest() != snapshots[FORK]["digest"]:
                    raise ValueError("practice changed parameters or optimizer")
            actor.load_state_dict(model.actor.state_dict())
            policy = p.actor_hash(actor)
            warm = pool.count < 15
            eps = max(0.05, 1 - pool.ticks / 10000)
            specs = pool.expected(pool.count, 1 if warm else 4)
            worlds = [None] * len(specs)
            if mixed:
                worlds[2:] = [bay_practice.template(s[1]) for s in specs[2:]]
            batch, proposals = wp.collect(actor, specs, eps, arm, cases=worlds if mixed else None)
            attempted = wp.wall_moves(batch, proposals)
            for row, case, greedy_wall in zip(batch, worlds, attempted, strict=True):
                bay_practice.admit(pool, row, policy, case)
                if warm:
                    continue
                ids = pool.sample(16)
                raw = pool.read(ids)
                data = bay_practice.mixed_batch(raw, False) if mixed else bp.augment(raw, False)
                collapse.line(
                    log,
                    {
                        "ids": ids.tolist(),
                        "scenario": int(row["seed"]),
                        "case": case.id if case else None,
                        "completed": bool(row["terminal"].any()),
                        "arrivals": int(row["arrived"].sum()),
                        "pair_blocks": int(row["blocked"][:, :2].sum()),
                        "greedy_walls": int(greedy_wall.sum()),
                        "decisions": int((row["alive"][:-1] & row["valid"][:, None]).sum()),
                        "raw": ablate.sha(raw),
                        "consumed": ablate.sha(data),
                        "train_ticks": pool.ticks,
                        "policy": policy,
                        "bits": 0,
                        "epsilon": eps,
                        **wp.update(model, data, arm),
                    },
                )
            if model.steps in (512, 1200, FORK, END):
                actor.load_state_dict(model.actor.state_dict())
                snapshots[model.steps] = {
                    "actor": p.actor_hash(actor),
                    "digest": model.digest(),
                    "ticks": pool.ticks,
                    "bits": 0,
                }
                if model.steps >= FORK:
                    torch.save(actor.state_dict(), folder / f"actor-{model.steps}.pt")
                print(
                    arm,
                    seed,
                    model.steps,
                    pool.ticks,
                    round(perf_counter() - started, 2),
                    flush=True,
                )
    records.write(
        folder / "training.json",
        {"plan": plan, "snapshots": snapshots, "seconds": perf_counter() - started},
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", choices=wp.ARMS, default=list(wp.ARMS))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("duplicate run")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as workers:
        tasks = [workers.submit(fit, args.root, a, s) for s in args.seeds for a in args.arms]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
