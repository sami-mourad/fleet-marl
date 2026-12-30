"""Exploratory proposal credit with wall-to-wait dispatch and executed GRU history."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from scripts import ablate, bay_practice, collapse, wall_eval, wall_train
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts import wall_policy as wp

PLAN = ROOT / "docs/wall-credit-plan.md"
FORK, END = wall_train.FORK, wall_train.END


def hashes():
    return {**wall_train.hashes(), "wall_credit.py": records.sha(Path(__file__))}


def config(seed):
    return dict(wall_train.config("wait", seed), credit="proposal")


def executed_history(_module, args):
    """Actor.forward consumes executed actions. Learner.update still gathers the proposal."""
    obs, proposals = args
    invalid = wp.walls(obs[:, :-1]).gather(-1, proposals.unsqueeze(-1)).squeeze(-1)
    return obs, proposals.masked_fill(invalid, 0)


def requests(rows, greedy, eps):
    """Reconstruct each exploratory request from the collector's keyed RNG and check dispatch."""
    proposals = greedy.copy()
    for row, actions in zip(rows, proposals, strict=True):
        rng = np.random.default_rng([int(row["seed"]), int(row["episode"]), 41])
        for t in range(int(row["valid"].sum())):
            random = rng.random(4) < eps
            if random.any():
                actions[t, random] = rng.integers(5, size=random.sum())
            actions[t, ~row["alive"][t]] = 0
    verify_dispatch(rows, proposals)
    return proposals


def verify_dispatch(rows, proposals):
    if not np.array_equal(np.where(wp.wall_moves(rows, proposals), 0, proposals), rows["action"]):
        raise ValueError("proposal and wait dispatch disagree")


def fit(root, seed):
    folder = root / "fits" / f"credit-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    model = bp.learner("plain", seed)
    for net in (model.online, model.target):
        net["actor"].register_forward_pre_hook(executed_history)
    actor = bp.actor_for("plain", seed).eval()
    pool = p.Replay(bp.TASK, seed, 15, 4)
    proposals = np.zeros_like(pool.rows["action"])
    plan = config(seed)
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
    snapshots = {}
    started = perf_counter()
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
            cases = [None] * len(specs)
            if mixed:
                cases[2:] = [bay_practice.template(s[1]) for s in specs[2:]]
            rows, greedy = wp.collect(actor, specs, eps, "wait", cases=cases if mixed else None)
            draws = requests(rows, greedy, eps)
            for row, case, requested, bad in zip(
                rows, cases, draws, wp.wall_moves(rows, greedy), strict=True
            ):
                proposals[pool.count % len(proposals)] = requested
                bay_practice.admit(pool, row, policy, case)
                if warm:
                    continue
                ids = pool.sample(16)
                raw = pool.read(ids)
                data = bay_practice.mixed_batch(raw, False) if mixed else bp.augment(raw, False)
                chosen = proposals[ids % len(proposals)]
                verify_dispatch(data, chosen)
                # A temporary learner input only. The replay row retains the executed command.
                data["action"] = chosen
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
                        **model.update(data),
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
                    "credit",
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
    dest = root / "scores" / folder.name
    dest.mkdir(parents=True, exist_ok=False)
    records.write(dest / "run.json", wall_eval.receipt(folder, "credit", seed))
    for step in (FORK, END):
        actor = wall_eval.bay_eval.load(folder, step)
        label = f"{step}-wait"
        with (dest / f"{label}.jsonl").open("x") as f:
            for item in wall_eval.trials(actor, "wait"):
                collapse.line(f, item)
        val = wall_eval.validation(actor, "wait", step)
        records.write(dest / f"{label}-val.json", val)
        print("credit", seed, label, "validation", sum(r["csr"] for r in val), flush=True)
    records.write(dest / "manifest.json", {"files": records.artifacts(dest)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=wall_train.SEEDS, default=list(wall_train.SEEDS)
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("duplicate run")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as workers:
        tasks = [workers.submit(fit, args.root, s) for s in args.seeds]
        for task in tasks:
            task.result()
