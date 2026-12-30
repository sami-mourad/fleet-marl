"""Live local comparisons under the unchanged one-step progress-shaped QMIX objective."""

import argparse
import copy
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.learner import GAMMA, LR, SYNC_EVERY
from scripts import ablate, collapse, conflicts
from scripts import finish_probe as fp
from scripts import qmix_probe as p
from scripts.retirement import ARMS, install

CHECKS = (512, 720, 960, 1200, 1600, 2000, 2400)
PLAN = ROOT / "docs/retirement-plan.md"


def sources():
    return {
        **ablate.code_receipt(),
        **{
            x: records.sha(ROOT / "scripts" / x)
            for x in (
                "center.py",
                "retirement.py",
                "retire_study.py",
                "finish_probe.py",
                "conflicts.py",
            )
        },
    }


def settings(arm, seed, start):
    return {
        "arm": arm,
        "seed": seed,
        "start": start,
        "task": asdict(p.Task()),
        "variant": asdict(ARMS[arm]),
        "reward": "progress",
        "gamma": GAMMA,
        "lr": LR,
        "batch": 16,
        "worlds": 4,
        "prefill": 15,
        "target_every": SYNC_EVERY,
        "capacity": p.online.CAPACITY,
        "decay_ticks": 10000,
    }


@lru_cache(maxsize=1)
def diagnostic():
    task = p.Task(horizon=1)
    subjects = fp.starts(task, 256)
    return task, subjects, fp.pairs(task, subjects)


def assess(model, actor, pool, seed, path, scores, pairs, traces):
    step = model.steps
    item = {"digest": model.digest(), "actor": p.actor_hash(actor), "ticks": pool.ticks}
    for group in ("val", "fresh") if step in (512, 1200, 2400) else ("val",):
        result = p.evaluate(model.task, actor, seed, step, group, 100)
        collapse.line(scores, {"step": step, "group": group, "cases": result.pop("cases")})
        item[group] = result
    t, subjects, history = diagnostic()
    cases = fp.compare(t, model, subjects, history)
    collapse.line(pairs, {"step": step, "cases": cases})
    item["paired"] = fp.summarize(cases)
    if step in (512, 1200, 2400):
        traces[step] = conflicts.evaluate(actor)
        item["conflict"] = traces[step]["by_family"]
        torch.save(actor.state_dict(), path / f"actor-{step}.pt")
    print(
        path.name,
        step,
        item["val"]["all"],
        item["paired"]["chose_goal"],
        round(item["paired"]["target_gap"], 6),
        [row["team_successes"] for row in item.get("conflict", {}).values()],
        flush=True,
    )
    return item


def baseline(root, seed):
    source = root / ("m1plus/extension" if seed <= 12 else "replication/source")
    model, pool, first, last, events, digest = ablate.load(source, seed)
    # Check the uncollapsed stream, including duplicate lines, before comparing by step.
    with (source / f"progress-{seed}-1200" / "events.jsonl").open() as f:
        observed = [e["step"] for e in map(json.loads, f) if e["kind"] == "update"]
    if observed != list(range(513, 1201)):
        raise ValueError("original update sequence changed")
    return model, pool, first, last, events, digest


def fit(root, source, seed, arm, stop):
    folder = root / ("fork" if source else "scratch") / f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    task = p.Task()
    if source:
        model, pool, first, last, events, digest = baseline(source, seed)
    else:
        model = p.make_learner(task, seed, "cpu", "progress")
        pool = p.Replay(task, seed, 15, 4)
    before = model.digest()
    plan = settings(arm, seed, model.steps)
    actor = copy.deepcopy(model.actor).eval()
    install(model, arm)
    records.write(
        folder / "run.json",
        {
            "source": records.source_hashes(),
            "scripts": sources(),
            "machine": records.machine(),
            "versions": records.packages(),
            "plan": plan,
            "stop": stop,
            "plan_sha256": records.sha(PLAN),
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
        while True:
            actor.load_state_dict(model.actor.state_dict())
            policy = p.actor_hash(actor)
            step = model.steps
            if step in CHECKS:
                if source and step == 1200 and arm == "control":
                    state = p.state_digest(
                        {
                            "plan": first["plan"],
                            "learner": model.state_dict(),
                            "replay": pool.state_dict(),
                        }
                    )
                    if model.digest() != last["digest"] or state != digest:
                        raise ValueError("unmodified control failed to reproduce")
                item = assess(model, actor, pool, seed, folder, scores, pairs, traces)
                if (
                    source
                    and step == 512
                    and (
                        item["actor"] != first["actor_sha256"]
                        or item["val"]["all"] != first["validation"]["all"]
                    )
                ):
                    raise ValueError("fork policy changed")
                curve[step] = item
                if step == stop:
                    break
            warm = pool.count < 15
            eps = max(0.05, 1 - pool.ticks / 10000)
            rows, _ = p.collect_batch(task, actor, pool.expected(pool.count, 1 if warm else 4), eps)
            for row in rows:
                pool.append(row, policy)
                if warm:
                    continue
                ids = pool.sample(16)
                raw = pool.read(ids)
                batch = p.train_batch(task, raw, "progress")
                event = dict(
                    ids=ids.tolist(),
                    raw=ablate.sha(raw),
                    consumed=ablate.sha(batch),
                    epsilon=eps,
                    train_ticks=pool.ticks,
                    scenario=int(row["seed"]),
                    policy=policy,
                    **model.update(batch),
                )
                if source and model.steps <= 1200:
                    collapse.check_update(event, events[model.steps], arm)
                collapse.line(log, event)
    elapsed = perf_counter() - start
    records.write(folder / "conflicts.json", traces)
    p.save(folder, plan, model, pool)
    records.write(
        folder / "training.json",
        {
            "plan": plan,
            "curve": curve,
            "actor_sha256": policy,
            "steps": stop,
            "digest": model.digest(),
            "ticks": pool.ticks,
            "seconds": elapsed,
            "heldout": None,
        },
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, help="prior collapse evidence root to fork at 512")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=["control", "anchor"])
    parser.add_argument("--stop", type=int, choices=(1200, 2400), default=2400)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    a = parser.parse_args()
    if (
        len(set(a.seeds)) != len(a.seeds)
        or len(set(a.arms)) != len(a.arms)
        or any(s not in (range(10, 16) if a.source else range(2**31)) for s in a.seeds)
    ):
        parser.error("use unique arms and seeds, with 10–15 for the 512 fork")
    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as executor:
        jobs = [
            executor.submit(fit, a.root, a.source, seed, arm, a.stop)
            for arm in a.arms
            for seed in a.seeds
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
