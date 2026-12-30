"""Repeat the matched control after training succeeds. Frozen validation only."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records
from fleetbench.world import scores
from scripts import diagnose_team, stress
from scripts.deploy import load_actor

KEYS = [(i, 1000 + i, 512) for i in range(100)]


def check(folder, stream, label):
    actor = load_actor(folder)
    run = records.read(folder / "training.json")
    if run["steps"] != 512 or run["validation"]["n"] != 100:
        raise ValueError("expected a 512-step validation checkpoint")
    result = diagnose_team.evaluate("qmix-" + label, actor, stream, KEYS)
    if (
        result["team"]["all_arrive"] != run["validation"]["all"]
        or result["team"]["arrivals"] != run["validation"]["individuals"]
    ):
        raise ValueError("frozen baseline drift")
    result["actor"] = run["actor_sha256"]
    result["wait_5pct"] = {}
    # Same selected time slots for each compared policy and each common scenario.
    for tape in (717, 718, 719):
        mask = np.stack(
            [np.random.default_rng([s, tape]).random((24, 4)) < 0.05 for _, s, _ in KEYS]
        )
        rows, requested = stress.execute(actor, False, mask, KEYS)
        result["wait_5pct"][str(tape)] = {
            "teams": int(rows["terminal"].sum()),
            "arrivals": int(rows["arrived"].sum()),
            "changed": int((requested != rows["action"]).sum()),
            "teams_by_start": rows["terminal"].any(1).astype(int).tolist(),
            **scores(rows),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extension", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = clock()
    a.out.mkdir(parents=True, exist_ok=False)
    records.write(
        a.out / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "command": ["python", "scripts/peer_check.py", *sys.argv[1:]],
            "scripts": {
                s: records.sha(Path(__file__).with_name(s))
                for s in ["diagnose_team.py", "stress.py", "deploy.py", "peer_check.py"]
            },
        },
    )
    report = {}
    with (a.out / "routes.jsonl").open("x") as stream:
        for arm in ("progress", "spatial"):
            for seed in (10, 11, 12):
                key = f"{arm}-{seed}-512"
                report[key] = check(a.extension / key, stream, key)
                print(
                    key,
                    json.dumps(
                        [
                            report[key][field]["all_arrive"]
                            for field in ["team", "masked", "isolated"]
                        ]
                    ),
                    flush=True,
                )
    records.write(a.out / "summary.json", report)
    records.write(
        a.out / "manifest.json", {"elapsed_ns": clock() - start, "files": records.artifacts(a.out)}
    )


if __name__ == "__main__":
    main()
