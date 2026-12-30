"""Score two fixed masked checkpoints per arm. The new cases never enter replay."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from scripts import ablate, bay_eval, collapse, conflicts, mixing_cases, wall_cases, wall_eval
from scripts import mixing_train as train

HOLDOUT = "1d62075e3d6c0110ac4df0a3bae3ca28f2ab37970a186261c1e41d6f0746e40d"
STEPS = (train.FORK, train.END)


def check_fit(folder, arm, seed):
    run = records.read(folder / "run.json")
    if not (
        records.verify(folder)["source_matches"]
        and run["plan"] == train.config(arm, seed)
        and run["scripts"] == train.hashes()
        and run["plan_sha256"] == records.sha(train.PLAN)
        and mixing_cases.fingerprint() == HOLDOUT
        and wall_cases.fingerprint()
        == records.read(train.LOCK)["contract"]["evaluation"]["fresh_sha256"]
    ):
        raise ValueError(f"changed fit or evaluation plan for {arm}-{seed}")


def receipt(folder, arm, seed):
    return {
        "arm": arm,
        "seed": seed,
        "source": records.source_hashes(),
        "scripts": {
            p.name: records.sha(p)
            for p in [
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in (bay_eval, conflicts, mixing_cases, wall_cases, wall_eval)
                ],
            ]
        },
        "training_manifest": records.sha(folder / "manifest.json"),
        "fresh": HOLDOUT,
        "prior": wall_cases.fingerprint(),
    }


def score(folder, step):
    actor = bay_eval.load(folder, step)
    # Keep the archived evaluation batch shape intact. The new cases are a separate batch.
    prior = wall_eval.trials(actor, "mask")
    new = wall_eval.trials(actor, "mask", mixing_cases.fixtures())
    return prior + new, wall_eval.validation(actor, "mask", step)


def evaluate(root, arm, seed):
    folder = root / "fits" / f"{arm}-{seed}"
    check_fit(folder, arm, seed)
    dest = root / "scores" / folder.name
    dest.mkdir(parents=True, exist_ok=False)
    records.write(dest / "run.json", receipt(folder, arm, seed))
    for step in STEPS:
        data, val = score(folder, step)
        with (dest / f"{step}-mask.jsonl").open("x") as f:
            for r in data:
                collapse.line(f, r)
        records.write(dest / f"{step}-mask-val.json", val)
        clean = sum(r["stats"]["yield_clean"] for r in data if r["family"] in mixing_cases.FAMILIES)
        print(
            folder.name,
            step,
            "new clean",
            clean,
            "validation",
            sum(r["csr"] for r in val),
            flush=True,
        )
    records.write(dest / "manifest.json", {"files": records.artifacts(dest)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate seed")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as pool:
        tasks = [pool.submit(evaluate, args.root, a, s) for s in args.seeds for a in train.ARMS]
        for t in tasks:
            t.result()


if __name__ == "__main__":
    main()
