"""Train a spatial QMIX actor on POGEMA with a training-only potential."""

import argparse
import copy
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns as clock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import online, profile, records
from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import GAMMA, LR, SYNC_EVERY, Learner
from fleetbench.world import Task
from scripts import qmix_probe as probe
from scripts.spatial import Actor


def model(t, seed, device, peers):
    learner = Learner(t, seed, device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        learner.online["actor"] = Actor(t, peers=peers).to(device)
    learner.target = copy.deepcopy(learner.online).eval().requires_grad_(False)
    learner.optim = torch.optim.Adam(learner.online.parameters(), lr=LR, foreach=False)
    return learner


def train(out, t, seed, steps, device, peers, eval_n):
    batch, worlds, prefill = 16, 4, 15
    if steps < worlds or steps % worlds or not 1 <= eval_n <= 200:
        raise ValueError("Use complete four-episode waves and 1–200 validation starts")
    plan = {
        "task": asdict(t),
        "seed": seed,
        "arm": "spatial" if peers else "geometry",
        "worlds": worlds,
        "batch": batch,
        "prefill": prefill,
        "gamma": GAMMA,
        "lr": LR,
        "decay": 10000,
        "target_every": SYNC_EVERY,
        "device": str(device),
        "capacity": online.CAPACITY,
        "reward": "progress",
    }
    learner = model(t, seed, device, peers)
    actor = copy.deepcopy(learner.actor).cpu().eval()
    replay = probe.Replay(t, seed, prefill, worlds)
    sampled, curve = 0, []
    start = clock()
    with (out / "events.jsonl").open("x") as stream:

        def log(**fields):
            stream.write(json.dumps(fields, allow_nan=False, separators=(",", ":")) + "\n")

        while learner.steps < steps:
            warm = replay.count < prefill
            size = 1 if warm else worlds
            actor.load_state_dict(learner.actor.state_dict())
            policy = actor_hash(actor)
            keys = replay.expected(replay.count, size)
            epsilon = max(0.05, 1 - replay.ticks / plan["decay"])
            before = clock()
            rows, times = collect_batch(t, actor, keys, epsilon)
            log(
                kind="wave",
                first=replay.count,
                size=size,
                version=learner.steps,
                actor=policy,
                epsilon=epsilon,
                elapsed_ns=clock() - before,
                forward_ns=sum(times["forward_ns"]),
                env_ns=sum(times["step_ns"]),
            )
            for row in rows:
                replay.append(row, policy)
                log(
                    kind="collect",
                    episode=replay.count - 1,
                    seed=int(row["seed"]),
                    train_ticks=replay.ticks,
                    version=int(row["version"]),
                    **online._outcome(row),
                )
                if warm:
                    continue
                ids = replay.sample(batch)
                draw = probe.train_batch(t, replay.read(ids), "progress")
                before = clock()
                stats = learner.update(draw)
                sampled += stats["sampled_ticks"]
                log(
                    kind="update",
                    ids=ids.tolist(),
                    update_ns=clock() - before,
                    train_ticks=replay.ticks,
                    **stats,
                )
            stream.flush()
            if not warm and learner.steps % 120 == 0:
                actor.load_state_dict(learner.actor.state_dict())
                val = probe.evaluate(t, actor, seed, learner.steps, "val", 20)
                val.pop("cases")
                curve.append(dict(steps=learner.steps, ticks=replay.ticks, **val))
    train_s = (clock() - start) / 1e9
    actor.load_state_dict(learner.actor.state_dict())
    torch.save(actor.state_dict(), out / "actor.pt")
    result = {
        "plan": plan,
        "steps": learner.steps,
        "ticks": replay.ticks,
        "episodes": replay.count,
        "sampled_ticks": sampled,
        "initial_step": 0,
        "train_s": train_s,
        "curve": curve,
        "actor_sha256": actor_hash(actor),
        "digest": learner.digest(),
        "heldout": None,
        "validation": probe.evaluate(t, actor, seed, steps, "val", eval_n),
    }
    records.write(out / "training.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--no-peers", action="store_true")
    parser.add_argument("--eval-n", type=int, default=100)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    start = clock()
    sources = {
        f: records.sha(Path(__file__).with_name(f))
        for f in ["qmix_probe.py", "spatial.py", "navigation.py"]
    }
    records.write(
        args.out / "run.json",
        {
            "command": ["python", "scripts/navigation.py", *sys.argv[1:]],
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "scripts": sources,
        },
    )
    device = profile.resolve(args.device)
    records.write(args.out / "device.json", profile.describe(device))
    d = train(args.out, Task(), args.seed, args.steps, device, not args.no_peers, args.eval_n)
    records.write(
        args.out / "manifest.json",
        {"elapsed_ns": clock() - start, "files": records.artifacts(args.out)},
    )
    print(args.out, d["steps"], d["ticks"], d["validation"]["all"], d["validation"]["individuals"])


if __name__ == "__main__":
    main()
