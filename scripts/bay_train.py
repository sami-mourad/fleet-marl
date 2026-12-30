"""Train the attention by pre-action heading experiment on the original shelf distribution."""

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
from scripts import ablate, collapse
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts import retire_study as study

SEEDS = tuple(range(16, 22))
CHECKS = (512, 1200, 2400)
PLAN = ROOT / "docs/bay-plan.md"


def hashes():
    return {
        **study.sources(),
        **{
            k: records.sha(ROOT / "scripts" / k)
            for k in ("bay_policy.py", "bay_train.py", "spatial.py", "bay_cases.py")
        },
    }


def config(arm, seed):
    return {
        **study.settings("anchor", seed, 0),
        "policy": arm,
        "context": bp.ARMS[arm][0],
        "heading": bp.ARMS[arm][1],
        "raw_replay": "silent",
        "updates": 2400,
    }


def fit(root, arm, seed):
    folder = root / "shelves" / f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model = bp.learner(arm, seed)
    actor = bp.actor_for(arm, seed).eval()
    pool = p.Replay(bp.TASK, seed, 15, 4)
    plan = config(arm, seed)
    radio = plan["heading"]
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
            "actor_parameters": sum(v.numel() for v in actor.parameters()),
        },
    )
    start = perf_counter()
    snapshots = {}
    bits = 0
    with (folder / "updates.jsonl").open("x") as log:
        while model.steps < CHECKS[-1]:
            actor.load_state_dict(model.actor.state_dict())
            policy = p.actor_hash(actor)
            warm = pool.count < 15
            eps = max(0.05, 1 - pool.ticks / 10000)
            specs = pool.expected(pool.count, 1 if warm else 4)
            rows = bp.collect(actor, specs, eps, radio)
            for row in rows:
                pool.append(row, policy)
                bits += bp.payload(row.reshape(1)) if radio else 0
                if warm:
                    continue
                ids = pool.sample(16)
                raw = pool.read(ids)
                batch = bp.augment(raw, radio)
                event = {
                    "ids": ids.tolist(),
                    "scenario": int(row["seed"]),
                    "raw": ablate.sha(raw),
                    "consumed": ablate.sha(batch),
                    "train_ticks": pool.ticks,
                    "policy": policy,
                    "bits": bits,
                    "epsilon": eps,
                    **model.update(batch),
                }
                collapse.line(log, event)
            if model.steps in CHECKS:
                actor.load_state_dict(model.actor.state_dict())
                torch.save(actor.state_dict(), folder / f"actor-{model.steps}.pt")
                snapshots[model.steps] = {
                    "actor": p.actor_hash(actor),
                    "digest": model.digest(),
                    "ticks": pool.ticks,
                    "bits": bits,
                }
                print(
                    arm, seed, model.steps, pool.ticks, round(perf_counter() - start, 2), flush=True
                )
    p.save(folder, plan, model, pool)
    records.write(
        folder / "training.json",
        {"plan": plan, "snapshots": snapshots, "seconds": perf_counter() - start},
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arms", nargs="+", choices=list(bp.ARMS), default=list(bp.ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 9))
    a = parser.parse_args()
    if len(set(a.arms)) != len(a.arms) or len(set(a.seeds)) != len(a.seeds):
        parser.error("repeated arms or seeds")
    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as executor:
        jobs = [executor.submit(fit, a.root, arm, seed) for seed in a.seeds for arm in a.arms]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
