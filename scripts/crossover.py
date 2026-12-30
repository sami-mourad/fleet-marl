"""Live PS crossover. Change delivery size and overlap inside each paired seed."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import profile, records
from fleetbench.learner import Learner, state_digest
from fleetbench.transport import Transport
from fleetbench.world import Task
from scripts import pipeline

MODES = {
    "K2_serial": ("PS", 2, False),
    "K2_async": ("PS", 2, True),
    "K4_serial": ("PS", 4, False),
    "K4_async": ("PS", 4, True),
}
CONTRASTS = [
    ("K2_serial", "K4_serial"),
    ("K2_async", "K4_async"),
    ("K2_async", "K2_serial"),
    ("K4_async", "K4_serial"),
]


def design(seeds):
    """Randomly relabel and shuffle a balanced four-period Williams design."""
    rng = np.random.default_rng([2718, *seeds])
    orders = []
    while len(orders) < len(seeds):
        labels = rng.permutation(list(MODES)).tolist()
        for offset in rng.permutation(4).tolist():
            orders.append([labels[(i + offset) % 4] for i in (0, 1, 3, 2)])
    return [{"seed": s, "order": order} for s, order in zip(seeds, orders)]


def check_trial(trial, events, waves):
    """Independently reproduce the trial work digest and delivery statistics."""
    mode = trial["mode"]
    _, k, overlap = MODES[mode]
    if len(events) != waves or trial["work"]["updates"] != waves:
        raise ValueError("Incomplete wave plan")
    ages, trace = [], []
    for i, event in enumerate(events):
        first = pipeline.BATCH * i
        if (
            event["wave"] != i
            or event["seed"] != trial["seed"]
            or event["mode"] != mode
            or event["ids"] != list(range(first, first + pipeline.BATCH))
            or event["version"] != max(0, i - 1)
            or event["policy_lag"] != min(1, i)
            or event["collect_end_ns"] > event["update_start_ns"]
        ):
            raise ValueError("Unplanned wave or policy")
        if i:
            previous = events[i - 1]
            observed = pipeline.overlap_ns(
                event["collect_start_ns"],
                event["collect_end_ns"],
                previous["update_start_ns"],
                previous["update_end_ns"],
            )
            if observed != event["overlap_ns"] or (observed and not overlap):
                raise ValueError("Incorrect stage overlap")
        deliveries = sorted(event["deliveries"], key=lambda d: d["offset"])
        if len(deliveries) * k != pipeline.BATCH:
            raise ValueError("Unexpected delivery count")
        for j, d in enumerate(deliveries):
            if (
                d["arm"] != "PS"
                or d["k"] != k
                or d["q"] != 1
                or d["offset"] != j * k
                or d["policy"] != event["policy"]
                or d["age_ms"] != (d["ack_ns"] - d["submit_ns"]) / 1e6
            ):
                raise ValueError("Incorrect delivery")
            ages.append(d["age_ms"])
        trace.append(
            [event[key] for key in ("ids", "version", "policy", "epsilon", "consumed", "loss")]
        )
    ticks = sum(e["ticks"] for e in events)
    p = records.tails(ages)
    if (
        trial["work"]["trace"] != state_digest(trace)
        or trial["work"]["ticks"] != ticks
        or trial["ticks_per_s"] != ticks / trial["elapsed_s"]
        or trial["delivery_age_ms"] != p
        or trial["age_misses"] != sum(v > pipeline.AGE_MS for v in ages)
        or trial["p95_within_budget"] != (p["p95"] <= pipeline.AGE_MS)
    ):
        raise ValueError("Work, timing or latency summary mismatch")


def compare(trials, seeds):
    cells = {(r["seed"], r["mode"]): r for r in trials}
    expected = {(s, m) for s in seeds for m in MODES}
    if set(cells) != expected or len(cells) != len(trials):
        raise ValueError("Incomplete or duplicated seed block")
    for (seed, mode), row in cells.items():
        if row["work"] != cells[seed, "K4_serial"]["work"]:
            raise ValueError(f"Different consumed work at {seed} in {mode}")
    paired = {}
    for test, base in CONTRASTS:
        ratios = [cells[s, test]["ticks_per_s"] / cells[s, base]["ticks_per_s"] for s in seeds]
        paired[f"{test}/{base}"] = {
            "ratios": ratios,
            "median": median(ratios),
            "wins": sum(v > 1 for v in ratios),
        }
    modes = {}
    for mode in MODES:
        group = [cells[s, mode] for s in seeds]
        rates = [r["ticks_per_s"] for r in group]
        ages = [r["delivery_age_ms"]["p95"] for r in group]
        modes[mode] = {
            "ticks_per_s": rates,
            "median_ticks_per_s": median(rates),
            "p95_ms": ages,
            "worst_p95_ms": max(ages),
            "max_ms": max(r["delivery_age_ms"]["maximum"] for r in group),
            "passed_seeds": sum(r["p95_within_budget"] for r in group),
            "misses": sum(r["age_misses"] for r in group),
            "deliveries": sum(r["delivery_age_ms"]["n"] for r in group),
            "median_update_overlap": median(r["overlap_fraction_of_update"] for r in group),
            "policy_p95_ms": [r["policy_age_ms"]["p95"] for r in group],
        }
    return {"seeds": seeds, "modes": modes, "paired": paired}


def measure(out, task, seeds, waves, device):
    trials = []
    with (
        Transport("PS", task, None, workers=2, credits=1, max_batch=4) as pool,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="collector") as executor,
        (out / "events.jsonl").open("x", encoding="utf8") as stream,
    ):
        # Exercise both shapes before timing. These episodes lie outside the trial plan.
        start = perf_counter_ns()
        warm = Learner(task, seeds[0], device)
        for i, k in enumerate((2, 4)):
            args = pool, seeds[0], waves + i, k, 0, pipeline.snapshot(warm)
            rows, _ = executor.submit(pipeline.collect, *args).result(timeout=60)
            warm.update(rows)
        del warm
        warm_s = (perf_counter_ns() - start) / 1e9
        original = pipeline.MODES
        try:
            pipeline.MODES = MODES
            for block in design(seeds):
                seed = block["seed"]
                for mode in block["order"]:
                    result, events = pipeline.trial(pool, executor, task, seed, mode, waves, device)
                    for event in events:
                        stream.write(
                            json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n"
                        )
                    stream.flush()
                    trials.append(result)
                compare(trials[-4:], [seed])
                print(f"Seed {seed} matched", flush=True)
        finally:
            pipeline.MODES = original
    return {"transport": pool.info, "warm_s": warm_s, "trials": trials}


def audit(out, metadata):
    raw = records.read(out / "trials.json")
    trials = raw["trials"]
    order = [(b["seed"], mode) for b in design(metadata["seeds"]) for mode in b["order"]]
    if order != [(r["seed"], r["mode"]) for r in trials]:
        raise ValueError("Trial order mismatch")
    with (out / "events.jsonl").open(encoding="utf8") as stream:
        for trial in trials:
            events = [json.loads(stream.readline()) for _ in range(metadata["waves"])]
            check_trial(trial, events, metadata["waves"])
        if stream.read():
            raise ValueError("Extra wave records")
    return compare(trials, metadata["seeds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15, 16, 17])
    parser.add_argument("--waves", type=int, default=12)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if (
        not 2 <= args.waves <= 120
        or len(args.seeds) != len(set(args.seeds))
        or any(not 0 <= s < 2**31 for s in args.seeds)
    ):
        parser.error("Expected 2–120 waves and distinct seeds in [0, 2^31)")
    out = args.out
    if args.verify:
        print(records.verify(out))
        summary = audit(out, records.read(out / "run.json"))
        if summary != records.read(out / "summary.json"):
            raise ValueError("Summary mismatch")
    else:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        start = perf_counter_ns()
        task = Task()
        out.mkdir(parents=True, exist_ok=False)
        metadata = {
            "seeds": args.seeds,
            "waves": args.waves,
            "device": args.device,
            "task": asdict(task),
            "orders": design(args.seeds),
            "budget_ms": pipeline.AGE_MS,
            "modes": MODES,
            "machine": records.machine(),
            "versions": records.packages(),
            "source": records.source_hashes(),
            "script": records.sha(Path(__file__)),
            "pipeline": records.sha(Path(pipeline.__file__)),
        }
        records.write(out / "run.json", metadata)
        try:
            device = profile.resolve(args.device)
            records.write(out / "device.json", profile.describe(device))
            records.write(out / "trials.json", measure(out, task, args.seeds, args.waves, device))
            summary = audit(out, metadata)
            records.write(out / "summary.json", summary)
        except BaseException as exc:
            records.write(out / "failure.json", {"error": type(exc).__name__, "detail": str(exc)})
            raise
        records.write(
            out / "manifest.json",
            {
                "elapsed_ns": perf_counter_ns() - start,
                "files": records.artifacts(out),
            },
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
