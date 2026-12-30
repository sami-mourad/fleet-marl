"""Exploratory control using every recorded original transition in its original order."""

import argparse
import copy
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records
from scripts import ablate, collapse
from scripts import qmix_probe as p
from scripts import retire_study as study
from scripts.retirement import install


def fit(root, source, seed):
    folder = root / "tape" / f"anchor-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model, pool, _, _, events, _ = study.baseline(source, seed)
    tape = ablate.read_tape(source / "causes", seed, ablate.Arm("tape"), model)
    actor = copy.deepcopy(model.actor).eval()
    before = model.digest()
    plan = {**study.settings("anchor", seed, 512), "recorded": ablate.sha(tape)}
    install(model, "anchor")
    records.write(
        folder / "run.json",
        {
            "source": records.source_hashes(),
            "scripts": {**study.sources(), "retire_tape.py": records.sha(Path(__file__))},
            "machine": records.machine(),
            "versions": records.packages(),
            "plan": plan,
            "stop": 1200,
            "plan_sha256": records.sha(study.PLAN),
            "original": before,
            "initial": model.digest(),
        },
    )
    curve, traces = {}, {}
    start = perf_counter()
    with (
        (folder / "updates.jsonl").open("x") as log,
        (folder / "evaluations.jsonl").open("x") as scores,
        (folder / "paired.jsonl").open("x") as pairs,
    ):
        curve[512] = study.assess(model, actor, pool, seed, folder, scores, pairs, traces)
        for row in tape:
            pool.append(row, "recorded")
            ids = pool.sample(16)
            raw = pool.read(ids)
            batch = p.train_batch(model.task, raw, "progress")
            expected = events[model.steps + 1]
            if ids.tolist() != expected["ids"] or ablate.sha(batch) != expected["consumed"]:
                raise ValueError("sampled minibatch differs from original trajectory")
            collapse.line(
                log,
                {
                    "ids": ids.tolist(),
                    "consumed": expected["consumed"],
                    "raw": ablate.sha(raw),
                    "scenario": int(row["seed"]),
                    "train_ticks": pool.ticks,
                    **model.update(batch),
                },
            )
            if model.steps in study.CHECKS:
                actor.load_state_dict(model.actor.state_dict())
                curve[model.steps] = study.assess(
                    model, actor, pool, seed, folder, scores, pairs, traces
                )
    elapsed = perf_counter() - start
    records.write(folder / "conflicts.json", traces)
    p.save(folder, plan, model, pool)
    records.write(
        folder / "training.json",
        {
            "plan": plan,
            "curve": curve,
            "actor_sha256": p.actor_hash(actor),
            "steps": model.steps,
            "digest": model.digest(),
            "ticks": pool.ticks,
            "seconds": elapsed,
            "heldout": None,
        },
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    ablate.init()
    for seed in ablate.SEEDS:
        fit(args.root, args.source, seed)
