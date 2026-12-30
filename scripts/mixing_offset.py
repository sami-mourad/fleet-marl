"""Exploratory additive control retaining the state-only intercept F(s, 0) of QMIX."""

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
from fleetbench.learner import LR
from scripts import ablate, bay_practice, collapse
from scripts import bay_policy as bp
from scripts import mixing_eval as evaluation
from scripts import mixing_train as train
from scripts import qmix_probe as probe
from scripts import wall_policy as wp

PLAN = ROOT / "docs/mixing-offset-plan.md"


class StateOffset(train.AdditiveMixer):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, state, utility, alive):
        bias = self.original(state, torch.zeros_like(utility), alive)
        return bias + super().forward(state, utility, alive)


def learner(seed):
    model = train.learner("qmix", seed)
    for network in (model.online, model.target):
        head = network["mixer"]
        head.model = StateOffset(head.model).train(head.training)
    model.optim = torch.optim.Adam(model.online.parameters(), lr=LR, foreach=False)
    return model


def config(seed):
    return dict(train.config("vdn", seed), mixer="offset")


def hashes():
    return {
        **train.hashes(),
        "mixing_offset.py": records.sha(Path(__file__)),
        "mixing-plan.md": records.sha(train.PLAN),
    }


def fit(root, seed):
    """Replay the reference allocations with a separate receipt for this follow-up."""
    folder = root / "fits" / f"offset-{seed}"
    qmix = root / "fits" / f"qmix-{seed}"
    evaluation.check_fit(qmix, "qmix", seed)
    model = learner(seed)
    actor = bp.actor_for("plain", seed).eval()
    pool = probe.Replay(bp.TASK, seed, 15, 4)
    folder.mkdir(parents=True, exist_ok=False)
    records.write(
        folder / "run.json",
        {
            "plan": config(seed),
            "scripts": hashes(),
            "source": records.source_hashes(),
            "initial": model.digest(),
            "initial_actor": probe.actor_hash(actor),
            "parameters": train.sizes(model),
            "machine": records.machine(),
            "versions": records.packages(),
            "plan_sha256": records.sha(PLAN),
            "reference": records.sha(qmix / "manifest.json"),
        },
    )
    started = perf_counter()
    snapshots = {}
    with (folder / "updates.jsonl").open("x") as log:
        while model.steps < train.END:
            mixed = model.steps >= train.FORK
            if model.steps == train.FORK:
                bay_practice.extend_mixer(model)
                if model.digest() != snapshots[train.FORK]["digest"]:
                    raise ValueError("practice changed parameters or optimizer")
            actor.load_state_dict(model.actor.state_dict())
            policy = probe.actor_hash(actor)
            warm = pool.count < 15
            eps = max(0.05, 1 - pool.ticks / 10000)
            specs = pool.expected(pool.count, 1 if warm else 4)
            worlds = [None] * len(specs)
            if mixed:
                worlds[2:] = [bay_practice.template(s[1]) for s in specs[2:]]
            batch, proposals = wp.collect(
                actor, specs, eps, "mask", cases=worlds if mixed else None
            )
            for row, case, bad in zip(batch, worlds, wp.wall_moves(batch, proposals), strict=True):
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
                        "greedy_walls": int(bad.sum()),
                        "decisions": int((row["alive"][:-1] & row["valid"][:, None]).sum()),
                        "raw": ablate.sha(raw),
                        "consumed": ablate.sha(data),
                        "train_ticks": pool.ticks,
                        "policy": policy,
                        "bits": 0,
                        "epsilon": eps,
                        **wp.update(model, data, "mask"),
                    },
                )
            if model.steps in (512, 1200, train.FORK, train.END):
                actor.load_state_dict(model.actor.state_dict())
                snapshots[model.steps] = {
                    "actor": probe.actor_hash(actor),
                    "digest": model.digest(),
                    "ticks": pool.ticks,
                    "bits": 0,
                }
                if model.steps >= train.FORK:
                    torch.save(actor.state_dict(), folder / f"actor-{model.steps}.pt")
                print("offset", seed, model.steps, pool.ticks, flush=True)
    records.write(
        folder / "training.json",
        {"plan": config(seed), "snapshots": snapshots, "seconds": perf_counter() - started},
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    dest = root / "scores" / folder.name
    dest.mkdir(parents=True, exist_ok=False)
    records.write(dest / "run.json", evaluation.receipt(folder, "offset", seed))
    for step in evaluation.STEPS:
        data, val = evaluation.score(folder, step)
        with (dest / f"{step}-mask.jsonl").open("x") as out:
            for r in data:
                collapse.line(out, r)
        records.write(dest / f"{step}-mask-val.json", val)
    records.write(dest / "manifest.json", {"files": records.artifacts(dest)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seed")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as pool:
        jobs = [pool.submit(fit, args.root, s) for s in args.seeds]
        for job in jobs:
            job.result()
