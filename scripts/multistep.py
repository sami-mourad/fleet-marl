"""One exploratory five-step Double-Q continuation from the shaped update-512 fork."""

import argparse
import copy
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records
from fleetbench.learner import GAMMA, LR
from scripts import ablate as lab
from scripts import collapse
from scripts import qmix_probe as probe

N = 5
SEEDS = (10, 11, 12, 13, 14, 15)
CHECKS = (512, 720, 1200)


def prepare(shaped, n):
    """Return discounted rewards and an endpoint map into Q_next[B,T].

    Q_next[:, j] already evaluates the online-greedy action on frame j+1
    with the target networks. The learner applies the final factor of gamma.
    """
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive return length")
    valid = shaped["valid"]
    ticks = np.arange(valid.shape[1])[None, :]
    length = valid.sum(1, keepdims=True)
    done = shaped["terminal"] | shaped["timeout"]
    if (
        (length < 1).any()
        or not np.array_equal(valid, ticks < length)
        or not np.array_equal(done, ticks == length - 1)
    ):
        raise ValueError("Expected complete episodes with a single endpoint")
    span = np.clip(length - ticks, 0, n)
    endpoint = np.where(valid, ticks + span - 1, 0)
    terminal = np.take_along_axis(shaped["terminal"], endpoint, axis=1)
    # True terminal wins at coincident termination and truncation.
    factor = np.where(valid & ~terminal, GAMMA ** np.maximum(span - 1, 0), 0.0)
    batch = shaped.copy()
    total = np.zeros_like(valid, dtype=np.float64)
    for lag in range(min(n, valid.shape[1])):
        width = valid.shape[1] - lag
        total[:, :width] += GAMMA**lag * np.where(
            span[:, :width] > lag, shaped["reward"][:, lag:], 0.0
        )
    batch["reward"] = total
    return batch, torch.from_numpy(endpoint), torch.from_numpy(factor.astype("f4"))


def update(model, raw, n=N):
    """Keep full histories and the original optimizer, loss masks and hard sync."""
    shaped = probe.train_batch(model.task, raw, "progress")
    batch, endpoint, factor = prepare(shaped, n)

    def bootstrap(module, args, values):
        return values.gather(1, endpoint.to(values.device)) * factor.to(values.device)

    handle = model.target["mixer"].register_forward_hook(bootstrap)
    try:
        return model.update(batch)
    finally:
        handle.remove()


def train(source, root, seed):
    folder = root / f"multi-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    task = probe.Task()
    model, replay, first, _, reference, _ = lab.load(source, seed)
    records.write(
        folder / "run.json",
        {
            "command": ["python", "scripts/multistep.py", *sys.argv[1:]],
            "source": records.source_hashes(),
            "scripts": {**lab.code_receipt(), "multistep.py": records.sha(Path(__file__))},
            "machine": records.machine(),
            "versions": records.packages(),
            "seed": seed,
            "name": "multi",
            "start": lab.START,
            "initial": model.digest(),
            "lr": LR,
            "checkpoint": records.read(source / f"progress-{seed}-{lab.START}" / "checkpoint.json"),
            "scale": 1.0,
            "bootstrap": True,
            "n": N,
            "gamma": GAMMA,
            "off_policy_correction": False,
        },
    )
    actor = copy.deepcopy(model.actor).eval()
    curve = {}
    with (
        (folder / "updates.jsonl").open("x") as log,
        (folder / "evaluations.jsonl").open("x") as scores,
    ):
        while True:
            actor.load_state_dict(model.actor.state_dict())
            policy = probe.actor_hash(actor)
            step = model.steps
            if step in CHECKS:
                item = {"actor": policy, "digest": model.digest(), "ticks": replay.ticks}
                for group in ("val", "fresh"):
                    result = probe.evaluate(task, actor, seed, step, group, 100)
                    collapse.line(
                        scores, {"step": step, "group": group, "cases": result.pop("cases")}
                    )
                    item[group] = result
                if step == lab.START and item["val"]["all"] != first["validation"]["all"]:
                    raise ValueError("Fork evaluation changed")
                curve[step] = item
                if step == lab.STOP:
                    break
            keys = replay.expected(replay.count, lab.WAVE)
            eps = max(0.05, 1 - replay.ticks / first["plan"]["decay"])
            rows, _ = probe.collect_batch(task, actor, keys, eps)
            for row in rows:
                replay.append(row, policy)
                ids = replay.sample(lab.BATCH)
                if ids.tolist() != reference[model.steps + 1]["ids"]:
                    raise ValueError("Replay draw changed")
                raw = replay.read(ids)
                stats = update(model, raw)
                collapse.line(
                    log,
                    {
                        "ids": ids.tolist(),
                        "raw": lab.sha(raw),
                        "epsilon": eps,
                        "train_ticks": replay.ticks,
                        **stats,
                    },
                )
    torch.save(model.actor.state_dict(), folder / "actor.pt")
    records.write(folder / "result.json", {"name": "multi", "seed": seed, "curve": curve})
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    print(
        seed,
        [(step, entry["val"]["all"], entry["fresh"]["all"]) for step, entry in curve.items()],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extension", type=Path, help="source for seeds 10 through 12")
    p.add_argument("replication", type=Path, help="source for seeds 13 through 15")
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=lab.init
    ) as pool:
        jobs = [
            pool.submit(train, args.extension if s < 13 else args.replication, args.out, s)
            for s in SEEDS
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
