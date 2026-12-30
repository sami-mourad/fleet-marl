"""Single-worker PS replay with no advance knowledge of sender or link changes."""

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
from scripts import latency as lab

# Declared before the first dispatch. These are synthetic conditions.
ENVELOPE = [85, 11, 9]
TRACE = [
    [110, 6, 0],
    [350, 1, 1],
    [170, 0, 9],
    [85, 11, 9],
    [135, 8, 0],
    [90, 10, 0],
    [245, 1, 8],
    [100, 4, 0],
]
SEEDS = [51, 52, 53, 54, 55]
POLICIES = ["fixed4", "unknown", "local", "oracle"]
CREDITS = 4
MAX_BATCH = 8
SLOT_BYTES = CREDITS * MAX_BATCH * lab.BYTES
FLOOR_MS = 2.0


def plan():
    return {
        "seeds": SEEDS,
        "trace": TRACE,
        "envelope": ENVELOPE,
        "policies": POLICIES,
        "floor_ms": FLOOR_MS,
        "jitter_ms": lab.MARGIN_MS,
        "budget_ms": lab.LIMIT_MS,
        "calibration": lab.CALIBRATION,
        "rows": lab.ROWS,
        "row_bytes": lab.BYTES,
        "arm": "PS",
        "workers": 1,
        "max_batch": MAX_BATCH,
        "credits": CREDITS,
        "slot_bytes": SLOT_BYTES,
    }


def hint(policy, actual):
    if policy == "unknown":
        return ENVELOPE
    if policy == "local":
        return [*ENVELOPE[:2], actual[2]]
    if policy == "oracle":
        return actual
    raise ValueError("unknown information policy")


def bounded(load):
    b, s, h = load
    return b >= ENVELOPE[0] and 0 <= s <= ENVELOPE[1] and 0 <= h <= ENVELOPE[2]


def schedule(seed):
    rng = random.Random(seed)
    for i, k in enumerate(lab.CALIBRATION):
        yield i, "calibration", rng.sample(range(64), lab.ROWS), [k, 1]
    for i in range(len(TRACE)):
        ids = rng.sample(range(64), lab.ROWS)
        for policy in rng.sample(POLICIES, len(POLICIES)):
            yield i, policy, ids, None


def select(policy, state, load, calibration):
    if policy == "fixed4":
        return {"config": [4, 1]}
    overhead = {k: max(FLOOR_MS, v) for k, v in calibration.items()}
    return lab.guarded(state, hint(policy, load), overhead)


def resources(row):
    """Reconstruct active slots from submission/acknowledgement intervals."""
    k, q = row["config"]
    active, peak = {}, 0
    if not 1 <= k <= MAX_BATCH or not 1 <= q <= CREDITS:
        raise ValueError("Invalid batch size or credit depth")
    for event in sorted(row["deliveries"], key=lambda e: e["submit_ns"]):
        start, end, slot = event["submit_ns"], event["ack_ns"], event["slot"]
        active = {s: t for s, t in active.items() if t > start}
        if slot in active or not 0 <= slot < q or end < start:
            raise ValueError("Premature reuse or invalid slot")
        active[slot] = end
        peak = max(peak, len(active))
        if len(active) > q or event["depth"] != len(active):
            raise ValueError("Invalid outstanding-call accounting")
    return {"peak_calls": peak, "peak_payload_bytes": peak * k * lab.BYTES}


def block(seed, data, stream, pool=None):
    """Drive or replay one seed. Policy inputs never include future trace values."""
    samples, states, overhead = defaultdict(list), {}, {}
    generations = [0] * CREDITS
    previous_ack = 0
    for i, policy, ids, cal in schedule(seed):
        work = ids, study.digest(data[ids])
        load = [None, 0, 0] if cal else TRACE[i]
        speed, sender, hold = load
        state = states.setdefault(policy, lab.initial("announced"))
        begin = perf_counter_ns()
        decision = {"config": cal} if cal else select(policy, state, load, overhead)
        config = decision["config"]
        if pool is not None:
            row = adaptive._trial(pool, work, config, [sender, hold], lab.BYTES, speed)
        else:
            row = json.loads(stream.readline())
            if (row["seed"], row["policy"], row["window"]) != (seed, policy, i):
                raise ValueError("Mismatched trial")
            lab.audit_trial(row, data, ids, config, load)
        if cal:
            samples[cal[0]].extend(e["age_ms"] for e in row["deliveries"])
            overhead = lab.model(samples)
        elif policy != "fixed4":
            states[policy] = lab.observe("announced", state, decision, row["measurement"])[
                "next_state"
            ]
        duration = (perf_counter_ns() - begin) / 1e6
        if pool is not None:
            row.update(seed=seed, policy=policy, window=i, decision=decision, total_ms=duration)
            adaptive._line(stream, row)
            stream.flush()
            continue
        if row["decision"] != decision:
            raise ValueError("Decision mismatch")
        row.update(resources(row))
        for event in row["deliveries"]:
            slot = event["slot"]
            generations[slot] += 1
            if event["generation"] != generations[slot] or event["submit_ns"] < previous_ack:
                raise ValueError("Stale generation or undrained window")
        previous_ack = max(e["ack_ns"] for e in row["deliveries"])
        yield row


def aggregate(rows, cost):
    stats = lab.aggregate(rows, cost)
    stats["peak_calls"] = max(r["peak_calls"] for r in rows)
    stats["peak_payload_bytes"] = max(r["peak_payload_bytes"] for r in rows)
    if "forecasts" in rows[0]["decision"]:
        estimates = []
        for r in rows:
            entry = next(e for e in r["decision"]["forecasts"] if e["config"] == r["config"])
            if not entry["admitted"] or entry["age_estimate_ms"] > lab.LIMIT_MS:
                raise ValueError("Dispatch exceeded model budget")
            estimates.append(entry["age_estimate_ms"])
        stats["largest_estimate_ms"] = max(estimates)
        stats["windows_above_estimate"] = sum(
            age > estimate for age, estimate in zip(stats["window_p95_ms"], estimates)
        )
    return stats


def verify_data(out):
    if records.read(out / "plan.json") != plan():
        raise ValueError("Study plan changed")
    workers = records.read(out / "workers.json")
    by_policy, cost = defaultdict(list), defaultdict(float)
    with (out / "events.jsonl").open(encoding="utf8") as stream:
        for seed, worker in zip(SEEDS, workers, strict=True):
            data = study.corpus(lab.TASK, seed)
            info = worker["transport"]
            if (
                worker["corpus_sha256"] != study.digest(data)
                or seed != worker["seed"]
                or info["slot_bytes"] != SLOT_BYTES
                or info["credits"] != CREDITS
                or info["max_batch"] != MAX_BATCH
                or info["workers"] != 1
            ):
                raise ValueError("Pool geometry or corpus mismatch")
            for row in block(seed, data, stream):
                if row["policy"] == "calibration":
                    cost[seed] += row["total_ms"]
                else:
                    by_policy[row["policy"], seed].append(row)
        if stream.read():
            raise ValueError("Unexpected extra records")
    summary, per_seed = {}, {}
    for policy in POLICIES:
        entries = {
            str(s): aggregate(by_policy[policy, s], 0 if policy == "fixed4" else cost[s])
            for s in SEEDS
        }
        per_seed[policy] = entries
        rows = [r for s in SEEDS for r in by_policy[policy, s]]
        stats = aggregate(rows, 0 if policy == "fixed4" else sum(cost.values()))
        del stats["configs"], stats["window_p95_ms"]
        stats["passed_seeds"] = sum(entry["passed"] for entry in entries.values())
        stats["median_paired_ratio_to_fixed4"] = median(
            entry["episodes_per_s"] / per_seed["fixed4"][s]["episodes_per_s"]
            for s, entry in entries.items()
        )
        summary[policy] = stats
    return {"summary": summary, "per_seed": per_seed}


def sources():
    return {
        "source": records.source_hashes(),
        "guard_sha256": records.sha(Path(__file__)),
        "latency_sha256": records.sha(Path(lab.__file__)),
    }


def run(out):
    if not all(map(bounded, TRACE)):
        raise ValueError("Stress fixture violates declared load range")
    out.mkdir(parents=True, exist_ok=False)
    records.write(
        out / "run.json",
        {**sources(), "machine": records.machine(), "packages": records.packages()},
    )
    records.write(out / "plan.json", plan())
    workers = []
    with (out / "events.jsonl").open("x", encoding="utf8") as stream:
        for seed in SEEDS:
            data = study.corpus(lab.TASK, seed)
            with Transport(
                "PS", lab.TASK, data, workers=1, credits=CREDITS, max_batch=MAX_BATCH
            ) as pool:
                # The calibration deliveries also warm the pool and are fully charged.
                list(block(seed, data, stream, pool))
            workers.append(
                {"seed": seed, "corpus_sha256": study.digest(data), "transport": pool.info}
            )
            print(f"Seed {seed} complete", flush=True)
    records.write(out / "workers.json", workers)
    result = verify_data(out)
    records.write(out / "summary.json", result)
    records.write(
        out / "validation.json",
        {
            "calibration_windows": len(SEEDS) * len(lab.CALIBRATION),
            "paired_windows": len(SEEDS) * len(TRACE) * len(POLICIES),
            "reserved_slot_bytes": SLOT_BYTES,
            "checks": [
                "plans",
                "delivery bytes",
                "measurements",
                "load injection",
                "policy decisions",
                "pool geometry",
                "generation",
                "slot ownership",
                "active credits",
                "drained window boundaries",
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
        record = records.read(args.out / "run.json")
        if any(record[k] != v for k, v in sources().items()):
            raise ValueError("Source mismatch")
        result = verify_data(args.out)
        if records.read(args.out / "summary.json") != result:
            raise ValueError("Summary mismatch")
    else:
        result = run(args.out)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
