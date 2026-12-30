"""Reproduce the 40 ms replay stress test and evaluate unseen synthetic link changes."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import adaptive, records, study
from fleetbench.transport import Transport
from fleetbench.world import Task

TASK = Task()
BYTES = TASK.dtype().itemsize
LIMIT_MS = 40
MARGIN_MS = 4
ROWS = 32
SEEDS = list(range(41, 46))
# [synthetic link Mbit/s, sender delay ms, driver eligibility delay ms]
PROFILES = {
    "reference": [[100, s, d] for s, d in adaptive.HELD_OUT],
    "unseen": [[400, 0, 9], [85, 9, 1], [220, 1, 6], [96, 11, 0]],
}
TRACES = {name: [p for p in profiles for _ in range(3)] for name, profiles in PROFILES.items()}
POLICIES = ("fixed4", "fixed8", "rule", "announced", "stale")
GUARDED = ("announced", "stale")
GRID = adaptive._grid(1, ROWS, BYTES, 16 << 20)
HAND = {"workers": 1, "grid": GRID, "age_ms": LIMIT_MS}
CALIBRATION = [1, 2, 4, 8] * 2


def settings():
    return {
        "row_bytes": BYTES,
        "rows": ROWS,
        "seeds": SEEDS,
        "traces": TRACES,
        "policies": list(POLICIES),
        "limit_ms": LIMIT_MS,
        "margin_ms": MARGIN_MS,
        "calibration_k": CALIBRATION,
        "arm": "PS",
        "workers": 1,
        "grid": GRID,
    }


def guarded(state, hint, overhead):
    """Admit using a declared load and the local Q=1 calibration, never future windows."""
    speed, sender, hold = hint
    forecasts = []
    for k in (1, 2, 4, 8):
        service = overhead[str(k)] + sender + 8 * k * BYTES / (1000 * speed)
        n = ROWS // k
        for q in (1, 2, 4):
            risk = q * service + hold + MARGIN_MS
            duration = max(n * service + hold, (n // q) * (service + hold))
            forecasts.append(
                {
                    "config": [k, q],
                    "age_estimate_ms": risk,
                    "window_estimate_ms": duration,
                    "admitted": risk <= LIMIT_MS,
                }
            )
    candidates = [r for r in forecasts if r["admitted"]]
    if not candidates:
        raise ValueError("No configuration fits the declared latency budget")
    best = min(candidates, key=lambda r: r["window_estimate_ms"])
    prior = next((r for r in candidates if r["config"] == state["config"]), None)
    chosen, pending = state["config"], None
    if state["miss"]:
        k, q = chosen
        chosen = [k, q // 2] if q > 1 else [max(1, k // 2), 1]
        if not any(r["config"] == chosen for r in candidates):
            chosen = [1, 1]
        if not any(r["config"] == chosen for r in candidates):
            raise ValueError("No fallback admitted after a miss")
        reason = "backoff after miss"
    elif prior is None:
        chosen, reason = best["config"], "incumbent outside envelope"
    elif best["window_estimate_ms"] >= 0.95 * prior["window_estimate_ms"]:
        reason = "retain incumbent"
    elif state["pending"] == best["config"]:
        chosen, reason = best["config"], "confirmed improvement"
    else:
        pending, reason = best["config"], "await confirmation"
    return {
        "hint": hint,
        "config": chosen,
        "pending": pending,
        "reason": reason,
        "forecasts": forecasts,
    }


def hint_for(policy, trace, index):
    if policy == "announced":
        return trace[index]
    if policy == "stale":
        return trace[index - 1] if index else [85, 12, 0]
    raise ValueError("Unknown hint policy")


def initial(policy):
    if policy in GUARDED:
        return {"config": [4, 1], "pending": None, "miss": False}
    return {"config": [4 if policy == "fixed4" else 8, 1], "pending": None}


def decide(policy, state, trace, index, overhead):
    if policy in GUARDED:
        return guarded(state, hint_for(policy, trace, index), overhead)
    return {"config": state["config"]}


def observe(policy, state, decision, measurement):
    if policy == "rule":
        return adaptive._decide("rule", state, measurement, HAND)
    if policy in GUARDED:
        state = {
            "config": decision["config"],
            "pending": decision["pending"],
            "miss": measurement["age_ms"]["p95"] > LIMIT_MS,
        }
    return {"next_state": state}


def schedule(seed):
    rng = random.Random(seed)
    for i, k in enumerate(CALIBRATION):
        yield "calibration", i, "calibration", rng.sample(range(64), ROWS), [k, 1]
    for name, trace in TRACES.items():
        for i in range(len(trace)):
            ids = rng.sample(range(64), ROWS)
            for policy in rng.sample(POLICIES, len(POLICIES)):
                yield name, i, policy, ids, None


def model(samples):
    return {str(k): adaptive._tails(v)["p95"] for k, v in samples.items()}


def execute(seed, data, pool, stream):
    overhead = {}
    samples, states = defaultdict(list), {}
    for name, i, policy, ids, cal in schedule(seed):
        state = states.setdefault((name, policy), initial(policy))
        work = ids, study.digest(data[ids])
        trace = TRACES.get(name)
        speed, sender, hold = trace[i] if trace else (None, 0, 0)
        begin = perf_counter_ns()
        before = {"config": cal} if cal else decide(policy, state, trace, i, overhead)
        trial = adaptive._trial(pool, work, before["config"], [sender, hold], BYTES, speed)
        if cal:
            samples[cal[0]].extend(e["age_ms"] for e in trial["deliveries"])
            overhead = model(samples)
            after = {"calibration_ms_per_delivery": overhead}
        else:
            after = observe(policy, state, before, trial["measurement"])
            states[name, policy] = after["next_state"]
        total_ms = (perf_counter_ns() - begin) / 1e6
        trial.update(
            seed=seed,
            trace=name,
            window=i,
            policy=policy,
            before=before,
            after=after,
            total_ms=total_ms,
        )
        adaptive._line(stream, trial)
        stream.flush()


def aggregate(rows, cost):
    deliveries = [d for row in rows for d in row["deliveries"]]
    ages = [d["age_ms"] for d in deliveries]
    p95 = [r["measurement"]["age_ms"]["p95"] for r in rows]
    elapsed = sum(r["total_ms"] for r in rows)
    missed = [d for d in deliveries if d["age_ms"] > LIMIT_MS]
    return {
        "episodes": ROWS * len(rows),
        "deliveries": len(ages),
        "misses": len(missed),
        "late_episodes": sum(d["k"] for d in missed),
        "max_age_ms": max(ages),
        "pooled_p95_ms": adaptive._tails(ages)["p95"],
        "worst_window_p95_ms": max(p95),
        "passed": max(p95) <= LIMIT_MS,
        "windows": len(rows),
        "failed_windows": sum(t > LIMIT_MS for t in p95),
        "dispatch_and_decision_ms": sum(r["total_ms"] - r["elapsed_ms"] for r in rows),
        "calibration_ms": cost,
        "total_ms": elapsed + cost,
        "episodes_per_s": ROWS * len(rows) * 1000 / (elapsed + cost),
        "configs": [r["config"] for r in rows],
        "window_p95_ms": p95,
    }


def audit_trial(row, data, ids, config, load):
    speed, sender, hold = load
    k, q = config
    delay = sender + (8 * k * BYTES / (1000 * speed) if speed else 0)
    batch = data[ids]
    if (
        row["ids"] != ids
        or study.digest(batch) != row["digest"]
        or row["config"] != config
        or not row["total_ms"] >= row["elapsed_ms"] >= row["checked_ms"] > 0
    ):
        raise ValueError("Plan, payload or clock mismatch")
    ordered = sorted(row["deliveries"], key=lambda d: d["offset"])
    if len(ordered) != ROWS // k:
        raise ValueError("Missing delivery")
    for i, d in enumerate(ordered):
        start = i * k
        if (
            d["arm"] != "PS"
            or d["offset"] != start
            or (d["k"], d["q"]) != (k, q)
            or d["nbytes"] != k * BYTES
            or d["sender_ms"] != delay
            or d["eligibility_ms"] != hold
            or d["digest"] != study.digest(batch[start : start + k])
            or d["age_ms"] != (d["ack_ns"] - d["submit_ns"]) / 1e6
        ):
            raise ValueError("Delivery mismatch")
    if adaptive._measure(ordered, row["checked_ms"], ROWS) != row["measurement"]:
        raise ValueError("Telemetry mismatch")


def summarize(out):
    if records.read(out / "plan.json") != settings():
        raise ValueError("Protocol changed")
    groups, costs, per_seed = defaultdict(list), defaultdict(float), {}
    with (out / "events.jsonl").open(encoding="utf8") as stream:
        for seed in SEEDS:
            data = study.corpus(TASK, seed)
            samples, states = defaultdict(list), {}
            for name, i, policy, ids, cal in schedule(seed):
                row = json.loads(stream.readline())
                if (row["seed"], row["trace"], row["window"], row["policy"]) != (
                    seed,
                    name,
                    i,
                    policy,
                ):
                    raise ValueError("Unpaired or reordered work")
                state = states.setdefault((name, policy), initial(policy))
                trace = TRACES.get(name)
                before = {"config": cal} if cal else decide(policy, state, trace, i, model(samples))
                audit_trial(row, data, ids, before["config"], trace[i] if trace else (None, 0, 0))
                if cal:
                    samples[cal[0]].extend(e["age_ms"] for e in row["deliveries"])
                    costs[seed] += row["total_ms"]
                    after = {"calibration_ms_per_delivery": model(samples)}
                else:
                    after = observe(policy, state, before, row["measurement"])
                    states[name, policy] = after["next_state"]
                    groups[name, policy, seed].append(row)
                if row["before"] != before or row["after"] != after:
                    raise ValueError("Unreproducible decision")
        if stream.read():
            raise ValueError("Unexpected extra work")
    summary = {}
    for name in TRACES:
        summary[name] = {}
        per_seed[name] = {}
        for policy in POLICIES:
            entries = {
                str(s): aggregate(groups[name, policy, s], costs[s] if policy in GUARDED else 0)
                for s in SEEDS
            }
            per_seed[name][policy] = entries
            rows = [r for s in SEEDS for r in groups[name, policy, s]]
            stats = aggregate(rows, sum(costs.values()) if policy in GUARDED else 0)
            del stats["configs"], stats["window_p95_ms"]
            stats["passed_seeds"] = sum(v["passed"] for v in entries.values())
            stats["median_paired_ratio_to_fixed4"] = median(
                entry["episodes_per_s"] / per_seed[name]["fixed4"][s]["episodes_per_s"]
                for s, entry in entries.items()
            )
            summary[name][policy] = stats
    return {"summary": summary, "per_seed": per_seed}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    records.write(out / "plan.json", settings())
    records.write(
        out / "run.json",
        {
            "source": records.source_hashes(),
            "script_sha256": records.sha(Path(__file__)),
            "machine": records.machine(),
            "packages": records.packages(),
        },
    )
    pools = []
    with (out / "events.jsonl").open("x", encoding="utf8") as stream:
        for seed in SEEDS:
            data = study.corpus(TASK, seed)
            with Transport("PS", TASK, data, workers=1, credits=GRID["max_q"], max_batch=8) as pool:
                pool.fetch(range(8), k=8)
                execute(seed, data, pool, stream)
            pools.append(
                {"seed": seed, "corpus_sha256": study.digest(data), "transport": pool.info}
            )
            print(f"Seed {seed} complete", flush=True)
    records.write(out / "workers.json", pools)
    result = summarize(out)
    records.write(out / "summary.json", result)
    records.write(
        out / "validation.json",
        {
            "replayed_windows": sum(
                v["windows"] for g in result["summary"].values() for v in g.values()
            ),
            "calibration_windows": len(SEEDS) * len(CALIBRATION),
            "checked": [
                "schedule",
                "regenerated corpus and delivery bytes",
                "age clocks",
                "injection points",
                "telemetry",
                "decisions",
                "total cost",
            ],
        },
    )
    records.write(out / "manifest.json", {"files": records.artifacts(out)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify:
        print(records.verify(args.out))
        if records.read(args.out / "run.json")["script_sha256"] != records.sha(Path(__file__)):
            raise ValueError("Latency script differs from the recorded version")
        result = summarize(args.out)
        if records.read(args.out / "summary.json") != result:
            raise ValueError("Summary differs from replay")
    else:
        result = run(args.out)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
