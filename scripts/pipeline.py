"""One-wave asynchronous rollout/learner pipeline with a matched serial control."""

import argparse
import copy
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import online, profile, records
from fleetbench.collector import actor_hash
from fleetbench.learner import Learner, state_digest
from fleetbench.transport import Transport
from fleetbench.world import Task

BATCH = 8
AGE_MS = 40
# Runtime, worlds per delivery, overlap with the preceding update.
MODES = {
    "scalar": ("L", 1, False),
    "vector": ("L", 4, False),
    "vector_async": ("L", 4, True),
    "parallel": ("PS", 4, False),
    "parallel_async": ("PS", 4, True),
}


def overlap_ns(start, end, other_start, other_end):
    return max(0, min(end, other_end) - max(start, other_start))


def snapshot(learner):
    before = clock()
    actor = copy.deepcopy(learner.actor).cpu().eval().requires_grad_(False)
    return actor, {
        "version": learner.steps,
        "policy": actor_hash(actor),
        "snapshot_start_ns": before,
        "snapshot_ns": clock(),
    }


def collect(pool, seed, wave, k, accepted_ticks, frozen):
    actor, meta = frozen
    start = clock()
    ids = list(range(wave * BATCH, (wave + 1) * BATCH))
    specs = [(i, online._spec(seed, i)[1], meta["version"]) for i in ids]
    epsilon = max(0.05, 1 - accepted_ticks / online.DECAY_TICKS)
    rows, deliveries = pool.rollout(specs, actor, epsilon, k=k)
    end = clock()
    if rows["episode"].tolist() != ids or any(d["policy"] != meta["policy"] for d in deliveries):
        raise ValueError("unplanned episodes or policy")
    return rows, {
        **meta,
        "wave": wave,
        "ids": ids,
        "epsilon": epsilon,
        "deliveries": deliveries,
        "collect_start_ns": start,
        "collect_end_ns": end,
    }


def trial(pool, executor, task, seed, mode, waves, device):
    """Only the collector thread touches the transport. The main thread owns the learner."""
    arm, k, asynchronous = MODES[mode]
    if arm != pool.arm:
        raise ValueError("transport mismatch")
    learner = Learner(task, seed, device)
    initial = learner.digest()
    ticks = 0
    events = []
    start = clock()
    pending = executor.submit(collect, pool, seed, 0, k, 0, snapshot(learner))
    for wave in range(waves):
        rows, event = pending.result(timeout=60)
        current = int(rows["valid"].sum())
        ticks += current
        age = learner.steps - event["version"]
        if event["wave"] != wave or age != min(wave, 1):
            raise ValueError("unexpected collection order or policy age")
        # Freeze BEFORE this update even when the serial arm dispatches AFTER it.
        if wave + 1 < waves:
            args = (pool, seed, wave + 1, k, ticks, snapshot(learner))
            if asynchronous:
                pending = executor.submit(collect, *args)
        before = clock()
        stats = learner.update(rows)
        after = clock()
        overlap = 0
        if events:
            previous = events[-1]
            overlap = overlap_ns(
                event["collect_start_ns"],
                event["collect_end_ns"],
                previous["update_start_ns"],
                previous["update_end_ns"],
            )
        event.update(
            seed=seed,
            mode=mode,
            ticks=current,
            policy_lag=age,
            policy_age_ms=(before - event["snapshot_ns"]) / 1e6,
            update_start_ns=before,
            update_end_ns=after,
            overlap_ns=overlap,
            consumed=hashlib.sha256(rows.tobytes()).hexdigest(),
            **stats,
        )
        events.append(event)
        if wave + 1 < waves and not asynchronous:
            pending = executor.submit(collect, *args)
    elapsed = (clock() - start) / 1e9
    deliveries = [d for e in events for d in e["deliveries"]]
    ages = [d["age_ms"] for d in deliveries]
    p = records.tails(ages)
    overlap_s = sum(e["overlap_ns"] for e in events) / 1e9
    update_s = sum(e["update_end_ns"] - e["update_start_ns"] for e in events) / 1e9
    return {
        "seed": seed,
        "mode": mode,
        "work": {
            "initial": initial,
            "final": learner.digest(),
            "updates": learner.steps,
            "ticks": ticks,
            "trace": state_digest(
                [
                    [e[key] for key in ("ids", "version", "policy", "epsilon", "consumed", "loss")]
                    for e in events
                ]
            ),
        },
        "elapsed_s": elapsed,
        "ticks_per_s": ticks / elapsed,
        "updates_per_s": waves / elapsed,
        "overlap_s": overlap_s,
        "overlap_fraction_of_update": overlap_s / update_s,
        "overlapping_pairs": sum(e["overlap_ns"] > 0 for e in events),
        "update_s": update_s,
        "collection_s": sum(e["collect_end_ns"] - e["collect_start_ns"] for e in events) / 1e9,
        "max_policy_lag": max(e["policy_lag"] for e in events),
        "policy_age_ms": records.tails(e["policy_age_ms"] for e in events),
        "delivery_age_ms": p,
        "age_misses": sum(v > AGE_MS for v in ages),
        "p95_within_budget": p["p95"] <= AGE_MS,
    }, events


def paired(trials, seeds, modes):
    cells = {(r["mode"], r["seed"]): r for r in trials}
    expected = {(mode, seed) for mode in modes for seed in seeds}
    if set(cells) != expected or len(cells) != len(trials):
        raise ValueError("incomplete or duplicate trials")
    for (mode, seed), row in cells.items():
        if row["work"] != cells["scalar", seed]["work"]:
            raise ValueError(f"unequal learner work for {mode}, seed {seed}")
    comparisons = {}
    for test, base in (
        ("vector", "scalar"),
        ("vector_async", "vector"),
        ("parallel", "vector"),
        ("parallel_async", "parallel"),
        ("parallel_async", "vector_async"),
    ):
        if test not in modes:
            continue
        ratios = [cells[test, s]["ticks_per_s"] / cells[base, s]["ticks_per_s"] for s in seeds]
        comparisons[f"{test}/{base}"] = {
            "seeds": seeds,
            "ratios": ratios,
            "median": float(np.median(ratios)),
        }
    return comparisons


def run(out, task, seeds, waves, device, local_only):
    modes = [m for m, (arm, _, _) in MODES.items() if not local_only or arm == "L"]
    trials, runtimes = [], {}
    with ExitStack() as stack:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="collector")
        pools = {}
        for arm in ("L",) if local_only else ("L", "PS"):
            pool = stack.enter_context(
                Transport(arm, task, None, workers=1 if arm == "L" else 2, max_batch=4)
            )
            pools[arm] = pool
            runtimes[arm] = pool.info
        # Join outstanding collection before destroying any transport.
        stack.enter_context(executor)
        for pool in pools.values():
            warm = Learner(task, seeds[0], device)
            data, _ = executor.submit(collect, pool, seeds[0], waves, 4, 0, snapshot(warm)).result(
                timeout=60
            )
            warm.update(data)
            del warm
        with (out / "events.jsonl").open("x", encoding="utf8") as log:
            for seed in seeds:
                order = np.random.default_rng([seed, 314]).permutation(modes).tolist()
                for mode in order:
                    result, events = trial(
                        pools[MODES[mode][0]], executor, task, seed, mode, waves, device
                    )
                    for event in events:
                        log.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
                    log.flush()
                    trials.append(result)
                    print(mode, seed, round(result["ticks_per_s"]), "ticks/s", flush=True)
    return {
        "batch": BATCH,
        "waves": waves,
        "age_budget_ms": AGE_MS,
        "modes": modes,
        "trials": trials,
        "transports": runtimes,
        "paired": paired(trials, seeds, modes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--waves", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if (
        not 2 <= args.waves <= 120
        or not 0 <= min(args.seeds) <= max(args.seeds) < 2**31
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("use 2 to 120 waves and distinct non-negative seeds below 2^31")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    task = Task()
    start = clock()
    args.out.mkdir(parents=True, exist_ok=False)
    records.write(
        args.out / "run.json",
        {
            "command": ["python", "scripts/pipeline.py", *sys.argv[1:]],
            "source": records.source_hashes(),
            "script": records.sha(Path(__file__)),
            "task": asdict(task),
            "machine": records.machine(),
            "versions": records.packages(),
        },
    )
    try:
        device = profile.resolve(args.device)
        records.write(args.out / "device.json", profile.describe(device))
        report = run(args.out, task, args.seeds, args.waves, device, args.local_only)
        records.write(args.out / "pipeline.json", report)
    except BaseException as exc:
        records.write(args.out / "failure.json", {"error": type(exc).__name__, "detail": str(exc)})
        raise
    records.write(
        args.out / "manifest.json",
        {
            "elapsed_ns": clock() - start,
            "files": records.artifacts(args.out),
        },
    )
    print(json.dumps(report["paired"], indent=2))


if __name__ == "__main__":
    main()
