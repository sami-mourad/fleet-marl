"""M3 paired CPU fits under the frozen masked policy contract."""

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
from scripts import ablate, bay_practice, collapse, wall_train
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts import wall_policy as wp

ARMS = ("qmix", "vdn")
SEEDS = wall_train.SEEDS
FORK, END = wall_train.FORK, wall_train.END
PLAN = ROOT / "docs/mixing-plan.md"
LOCK = ROOT / "results/masked-baseline.json"


class AdditiveMixer(torch.nn.Module):
    """VDN residual. The fixed retirement prior is also additive across live agents."""

    def forward(self, state, utility, alive):
        return (utility * alive).sum(-1)


def learner(arm, seed):
    if arm not in ARMS:
        raise ValueError("unknown mixer")
    model = bp.learner("plain", seed)
    if arm == "vdn":
        for network in (model.online, model.target):
            mixer = network["mixer"]
            mixer.model = AdditiveMixer().train(mixer.training)
        # Drop the removed mixer parameters from Adam before its first update.
        model.optim = torch.optim.Adam(model.online.parameters(), lr=LR, foreach=False)
    return model


def hashes():
    return {
        **wall_train.hashes(),
        "mixing_train.py": records.sha(Path(__file__)),
        "masked-baseline.json": records.sha(LOCK),
    }


def config(arm, seed):
    if arm not in ARMS:
        raise ValueError("unknown mixer")
    return dict(wall_train.config("mask", seed), mixer=arm)


def sizes(model):
    return {
        name: sum(x.numel() for x in module.parameters()) for name, module in model.online.items()
    }


def fit(root, arm, seed):
    folder = root / "fits" / f"{arm}-{seed}"
    plan = config(arm, seed)
    model = learner(arm, seed)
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
            "initial_actor": p.actor_hash(actor),
            "parameters": sizes(model),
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
            batch, proposals = wp.collect(
                actor, specs, eps, "mask", cases=worlds if mixed else None
            )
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
                        **wp.update(model, data, "mask"),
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
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("duplicate run")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as workers:
        tasks = [
            workers.submit(fit, args.root, a, s)
            for j, s in enumerate(args.seeds)
            for a in (args.arms if j % 2 == 0 else args.arms[::-1])
        ]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
