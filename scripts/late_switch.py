"""Post-hoc recovery from the fully collapsed 1,200 checkpoints, with live replay."""

import argparse
import copy
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records
from scripts import ablate, collapse
from scripts import qmix_probe as p
from scripts import retire_study as study
from scripts.retire_report import compare_updates, require, rows
from scripts.retirement import install


def advance(model, pool, actor, stream):
    actor.load_state_dict(model.actor.state_dict())
    policy = p.actor_hash(actor)
    new, _ = p.collect_batch(model.task, actor, pool.expected(pool.count, 4), 0.05)
    for row in new:
        pool.append(row, policy)
        ids = pool.sample(16)
        raw = pool.read(ids)
        batch = p.train_batch(model.task, raw, "progress")
        collapse.line(
            stream,
            {
                "ids": ids.tolist(),
                "raw": ablate.sha(raw),
                "consumed": ablate.sha(batch),
                "train_ticks": pool.ticks,
                "scenario": int(row["seed"]),
                "policy": policy,
                "epsilon": 0.05,
                **model.update(batch),
            },
        )


def run(root, source, seed):
    folder = root / "late" / f"anchor-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    path = (
        source
        / ("m1plus/extension" if seed <= 12 else "replication/source")
        / f"progress-{seed}-1200"
    )
    require(records.verify(path)["source_matches"], path)
    previous = records.read(path / "training.json")
    collapse.check_plan(previous["plan"], seed)
    model = p.make_learner(p.Task(), seed, "cpu", "progress")
    pool = p.Replay(model.task, seed, 15, 4)
    p.restore(path / "checkpoint.pt", previous["plan"], model, pool)
    require(
        model.steps == 1200 and model.digest() == previous["digest"] and pool.ticks >= 10000, path
    )
    actor = copy.deepcopy(model.actor).eval()
    plan = study.settings("anchor", seed, 1200)
    install(model, "anchor")
    records.write(
        folder / "run.json",
        {
            "source": records.source_hashes(),
            "scripts": {**study.sources(), "late_switch.py": records.sha(Path(__file__))},
            "machine": records.machine(),
            "versions": records.packages(),
            "plan": plan,
            "stop": 2400,
            "original": previous["digest"],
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
        for step in (1200, 1600, 2000, 2400):
            while model.steps < step:
                advance(model, pool, actor, log)
            actor.load_state_dict(model.actor.state_dict())
            curve[step] = study.assess(model, actor, pool, seed, folder, scores, pairs, traces)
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


def audit(root):
    for seed in range(10, 16):
        folder = root / "late" / f"anchor-{seed}"
        base = root / "fork" / f"control-{seed}"
        for d in (folder, base):
            require(records.verify(d)["source_matches"], d)
        run = records.read(folder / "run.json")
        before = records.read(base / "training.json")["curve"]["1200"]
        require(
            run["scripts"] == {**study.sources(), "late_switch.py": records.sha(Path(__file__))}
            and run["plan"] == study.settings("anchor", seed, 1200)
            and run["original"] == before["digest"],
            folder,
        )
        reference = rows(base / "updates.jsonl")[1200 - 512 :]
        compare_updates(rows(folder / "updates.jsonl"), reference, 1200, 2400, False)
        result = records.read(folder / "training.json")
        curve = result["curve"]
        require(
            all(
                curve["1200"][k] == before[k]
                for k in ("actor", "val", "fresh", "conflict", "ticks")
            ),
            folder,
        )
        model = p.make_learner(p.Task(), seed, "cpu", "progress")
        install(model, "anchor")
        pool = p.Replay(model.task, seed, 15, 4)
        p.restore(folder / "checkpoint.pt", run["plan"], model, pool)
        require(
            model.steps == 2400 and model.digest() == curve["2400"]["digest"] == result["digest"],
            folder,
        )
        evaluated = rows(folder / "evaluations.jsonl")
        require(
            [(e["step"], e["group"]) for e in evaluated]
            == [
                (1200, "val"),
                (1200, "fresh"),
                (1600, "val"),
                (2000, "val"),
                (2400, "val"),
                (2400, "fresh"),
            ],
            folder,
        )
        for e in evaluated:
            value = curve[str(e["step"])][e["group"]]
            require(
                value["all"] == sum(c["csr"] for c in e["cases"]) and len(e["cases"]) == 100, folder
            )
        for group in ("val", "fresh"):
            final = p.evaluate(model.task, model.actor, seed, 2400, group, 100)
            final.pop("cases")
            require(final == curve["2400"][group], folder)
        cases = study.conflicts.evaluate(model.actor)
        require(
            cases == records.read(folder / "conflicts.json")["2400"]
            and cases["by_family"] == curve["2400"]["conflict"],
            folder,
        )
        t, subjects, pairs = study.diagnostic()
        require(
            study.fp.summarize(study.fp.compare(t, model, subjects, pairs))
            == curve["2400"]["paired"],
            folder,
        )
        print(seed, [curve[str(s)]["val"]["all"] for s in (1200, 1600, 2000, 2400)], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--source", type=Path, help="build from the collapse evidence, otherwise audit"
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    if args.source:
        with ProcessPoolExecutor(
            args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
        ) as executor:
            jobs = [executor.submit(run, args.root, args.source, s) for s in range(10, 16)]
            for job in jobs:
                job.result()
    else:
        ablate.init()
        audit(args.root)
