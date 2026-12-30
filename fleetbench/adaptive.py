"""Bounded replay delivery experiments. K and Q never change the sample plan."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from .transport import Transport

CALIBRATION = [(0, 0), (4, 0), (0, 4)]
HELD_OUT = [(1.5, 0), (0, 8), (11, 0), (0.5, 1.5)]
POLICIES = ("fixed", "rule", "tuned")


def _grid(workers, episodes, row_bytes, budget):
    """Admit a single pool up front, including unused credits at smaller K."""
    max_k = max(
        (k for k in (1, 2, 4, 8) if workers * k <= episodes and workers * k * row_bytes <= budget),
        default=0,
    )
    if not max_k:
        raise ValueError("Insufficient slot budget or work for one row per worker")
    candidates, excluded = [], []
    for k in (1, 2, 4, 8):
        for q in (1, 4, 16):
            if workers * k * q * row_bytes > budget:
                reason = "payload budget"
            elif workers * max_k * q * row_bytes > budget:
                reason = "preallocated pool budget"
            elif k * workers > episodes or q > math.ceil(episodes / (k * workers)):
                reason = "insufficient work"
            else:
                candidates.append([k, q])
                continue
            excluded.append({"config": [k, q], "reason": reason})
    max_q = max(q for _, q in candidates)
    return {
        "candidates": candidates,
        "excluded": excluded,
        "max_k": max_k,
        "max_q": max_q,
        "reserved_bytes": workers * max_q * max_k * row_bytes,
        "budget_bytes": budget,
    }


def _tails(samples):
    # Conservative empirical quantiles for windows with few deliveries.
    values = sorted(samples)
    return {
        "n": len(values),
        **{f"p{p}": values[math.ceil(p * (len(values) - 1) / 100)] for p in (50, 95, 99)},
    }


def _measure(events, elapsed_ms, episodes):
    upstream = [max(0.0, e["age_ms"] - e["queue_ms"] - e["post_service_ms"]) for e in events]
    return {
        "age_ms": _tails(e["age_ms"] for e in events),
        "wait_ms": _tails(e["wait_ms"] for e in events),
        "upstream_ms": median(upstream),
        "downstream_ms": median(e["post_service_ms"] for e in events),
        "work_ms": median(e["service_ms"] + e["packing_ms"] for e in events),
        "ms_per_row": elapsed_ms / episodes,
    }


def _serial_fit(samples, row_bytes):
    """Fit Q=1 end-to-end age and leave one payload size out for diagnosis."""
    points = {
        r["config"][0]: r["age_ms"]["p50"]
        for r in samples
        if r["profile"] == 0 and r["config"][1] == 1
    }
    if len(points) < 3:
        return {"unavailable": "need at least three payload sizes"}
    holdout = sorted(points)[-2]
    train = [k for k in points if k != holdout]
    slope, intercept = np.polyfit(train, [points[k] for k in train], 1).tolist()
    valid = slope > 0 and intercept >= 0
    prediction = intercept + slope * holdout
    return {
        "fit_k": train,
        "alpha_ms": intercept,
        "ms_per_episode": slope,
        "effective_payload_bytes_per_s": 1000 * row_bytes / slope if valid else None,
        "withheld_k": holdout,
        "observed_ms": points[holdout],
        "predicted_ms": prediction,
        "error_ms": prediction - points[holdout],
    }


def _predict(policy, current, observed, header):
    """Forecast the next window using telemetry available after this one."""
    k0, _ = current
    u, d = observed["upstream_ms"], observed["downstream_ms"]
    profile = None
    if policy == "tuned":
        # Match observed conditions under the current setting, then read the
        # whole response surface for that profile. Charge excess delay.
        ref = min(
            (row for row in header["calibration"] if row["config"] == current),
            key=lambda r: abs(r["upstream_ms"] - u) + abs(r["downstream_ms"] - d),
        )
        profile = ref["profile"]
        du = max(0, u - ref["upstream_ms"])
        dd = max(0, d - ref["downstream_ms"])
        surface = {tuple(r["config"]): r for r in header["calibration"] if r["profile"] == profile}

    forecasts = []
    for k, q in header["grid"]["candidates"]:
        if policy == "rule":
            # Worker compute and packing scale with rows. Remaining latency
            # is treated as fixed overhead, with at most Q calls in flight.
            worker = u + min(u, observed["work_ms"]) * (k / k0 - 1)
            age = worker * q + d
            cost = max(worker, (worker + d) / q) / (k * header["workers"])
        else:
            sample = surface[k, q]
            age = sample["age_ms"]["p95"] + q * du + dd
            cost = sample["ms_per_row"] + max(du, (du + dd) / q) / (k * header["workers"])
        forecasts.append(
            {
                "config": [k, q],
                "age_ms": age,
                "ms_per_row": cost,
                "rejected": "age" if age > header["age_ms"] else None,
            }
        )
    return profile, forecasts


def _initial(header):
    return {"config": [header["grid"]["max_k"], 1], "pending": None}


def _decide(policy, state, measurement, header):
    current = state["config"]
    profile, forecasts = _predict(policy, current, measurement, header)
    feasible = [r for r in forecasts if not r["rejected"]]
    incumbent = next(r for r in forecasts if r["config"] == current)
    chosen, pending = current, None
    best = min(feasible, key=lambda r: r["ms_per_row"]) if feasible else None
    if measurement["age_ms"]["p95"] > header["age_ms"]:
        k, q = current
        chosen = [k, q // 4] if q > 1 else [max(1, k // 2), 1]
        reason = "tail backoff" if chosen != current else "tail violation at minimum"
    elif not feasible:
        chosen, reason = [1, 1], "no forecast meets age budget"
    elif best["config"] == current or (
        not incumbent["rejected"] and best["ms_per_row"] >= 0.95 * incumbent["ms_per_row"]
    ):
        reason = "retain incumbent"
    elif state["pending"] == best["config"]:
        chosen, reason = best["config"], "second consecutive proposal"
    else:
        pending, reason = best["config"], "wait for confirmation"
    return {
        "profile": profile,
        "forecasts": forecasts,
        "reason": reason,
        "proposal": best["config"] if best else None,
        "next_state": {"config": chosen, "pending": pending},
    }


def replay(path: Path) -> int:
    """Recompute every adaptive decision from its saved inputs."""
    path = Path(path)
    with (path / "decisions.jsonl" if path.is_dir() else path).open(encoding="utf8") as f:
        header = json.loads(f.readline())
        states = {p: _initial(header) for p in ("rule", "tuned")}
        seen = {p: 0 for p in states}
        for line in f:
            record = json.loads(line)
            policy = record["policy"]
            expected = _decide(policy, states[policy], record["measurement"], header)
            if (
                record["window"] != seen[policy]
                or record["state"] != states[policy]
                or record["decision"] != expected
            ):
                raise ValueError(f"Decision mismatch for {policy} at window {seen[policy]}")
            states[policy] = expected["next_state"]
            seen[policy] += 1
        if any(n != header["total_windows"] for n in seen.values()):
            raise ValueError("Incomplete decision log")
    return sum(seen.values())


def _line(stream, value):
    stream.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")


def _trial(pool, plan, config, delays, row_bytes, bandwidth_mbps):
    ids, expected = plan
    k, q = config
    # A per-sender serialization delay, with no claim of network emulation.
    link_ms = 0 if bandwidth_mbps is None else 8 * k * row_bytes / (1000 * bandwidth_mbps)
    start = perf_counter_ns()
    rows, events = pool.fetch(
        ids, k=k, q=q, sender_ms=delays[0] + link_ms, eligibility_ms=delays[1]
    )
    digest = hashlib.sha256(rows.tobytes()).hexdigest()
    if digest != expected or len(events) != len(ids) // k:
        raise ValueError("Mismatched delivery count or replay content")
    checked_ms = (perf_counter_ns() - start) / 1e6
    measurement = _measure(events, checked_ms, len(ids))
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    return {
        "config": config,
        "sender_ms": delays[0],
        "eligibility_ms": delays[1],
        "bandwidth_delay_ms": link_ms,
        "ids": ids,
        "digest": digest,
        "checked_ms": checked_ms,
        "elapsed_ms": elapsed_ms,
        "deliveries": events,
        "measurement": measurement,
    }


def _aggregate(records, age_ms, calibration_ms=0):
    elapsed_ms = sum(r["elapsed_ms"] for r in records)
    decision_ms = sum(r["decision_ms"] for r in records)
    total_ms = elapsed_ms + calibration_ms + decision_ms
    worst = max(r["measurement"]["age_ms"]["p95"] for r in records)
    episodes = sum(len(r["ids"]) for r in records)
    return {
        "episodes": episodes,
        "elapsed_ms": elapsed_ms,
        "calibration_ms": calibration_ms,
        "decision_ms": decision_ms,
        "total_ms": total_ms,
        "episodes_per_s": 1000 * episodes / total_ms,
        "episodes_per_s_without_calibration": 1000 * episodes / (elapsed_ms + decision_ms),
        "worst_window_p95_ms": worst,
        "meets_age_budget": worst <= age_ms,
        "age_ms": _tails(e["age_ms"] for r in records for e in r["deliveries"]),
        "wait_ms": _tails(e["wait_ms"] for r in records for e in r["deliveries"]),
        "configs": [r["config"] for r in records],
    }


def run(
    out: Path,
    task,
    corpus,
    arm="PS",
    workers=1,
    seed=7,
    *,
    age_ms=40.0,
    slot_mib=16.0,
    episodes=32,
    windows=3,
    bandwidth_mbps=None,
):
    """Compare scheduling policies on identical streams of frozen episodes."""
    if any(type(v) is not int or v < 1 for v in (workers, episodes, windows)) or episodes % 8:
        raise ValueError("Use positive counts and a multiple of eight episodes")
    limits = [age_ms, slot_mib] + ([] if bandwidth_mbps is None else [bandwidth_mbps])
    if any(not math.isfinite(x) or x <= 0 for x in limits):
        raise ValueError("Budgets and bandwidth must be finite and positive")
    if not len(corpus) or corpus.ndim != 1 or corpus.dtype != task.dtype():
        raise ValueError("Invalid corpus")
    row_bytes = task.dtype().itemsize
    grid = _grid(workers, episodes, row_bytes, int(slot_mib * 2**20))
    if bandwidth_mbps is not None:
        longest_ms = 12 + 8 * grid["max_k"] * row_bytes / (1000 * bandwidth_mbps)
        if longest_ms >= 60_000:
            raise ValueError("Synthetic delay alone would exceed the transport timeout")
    rng = np.random.default_rng(seed)
    loads = [load for load in HELD_OUT for _ in range(windows)]

    def plan():
        ids = rng.choice(len(corpus), size=episodes, replace=len(corpus) < episodes).tolist()
        return ids, hashlib.sha256(corpus[ids].tobytes()).hexdigest()

    warmup_plan, diagnostic_plan, calibration_plan = plan(), plan(), plan()
    study_plans = [plan() for _ in loads]
    header = {
        "arm": arm,
        "workers": workers,
        "seed": seed,
        "age_ms": age_ms,
        "corpus_sha256": hashlib.sha256(corpus.tobytes()).hexdigest(),
        "row_bytes": row_bytes,
        "episodes": episodes,
        "bandwidth_mbps": bandwidth_mbps,
        "grid": grid,
        "total_windows": len(loads),
        "calibration": [],
    }
    offline = {f"K{k}Q{q}": [k, q] for k, q in grid["candidates"]}
    baseline = f"K{grid['max_k']}Q1"
    del offline[baseline]
    records = {p: [] for p in (*POLICIES, *offline)}
    states = {p: _initial(header) for p in POLICIES}
    diagnostics = []
    with (
        (out / "events.jsonl").open("x", encoding="utf8") as events,
        (out / "decisions.jsonl").open("x", encoding="utf8") as decisions,
    ):
        start = perf_counter_ns()
        with Transport(
            arm, task, corpus, workers=workers, credits=grid["max_q"], max_batch=grid["max_k"]
        ) as pool:
            startup_ms = (perf_counter_ns() - start) / 1e6

            def trial(phase, ids_and_digest, config, delays, **labels):
                data = _trial(pool, ids_and_digest, config, delays, row_bytes, bandwidth_mbps)
                _line(events, dict(phase=phase, **labels, **data))
                return data

            warm = trial("warmup", warmup_plan, [1, 1], (0, 0))
            probe = max(c for c in grid["candidates"] if c[0] <= 4 and c[1] <= 4)
            sweep = [(site, ms) for site in ("sender", "eligibility") for ms in (0, 1, 3, 6, 12)]
            rng.shuffle(sweep)
            for site, ms in sweep:
                delays = (ms, 0) if site == "sender" else (0, ms)
                data = trial("E06", diagnostic_plan, probe, delays, site=site)
                diagnostics.append(
                    dict(site=site, delay_ms=ms, config=probe, **data["measurement"])
                )

            start = perf_counter_ns()
            cells = [(i, c) for i in range(len(CALIBRATION)) for c in grid["candidates"]]
            rng.shuffle(cells)
            for profile, config in cells:
                data = trial(
                    "calibration", calibration_plan, config, CALIBRATION[profile], profile=profile
                )
                header["calibration"].append(
                    dict(profile=profile, config=config, **data["measurement"])
                )
            calibration_ms = (perf_counter_ns() - start) / 1e6
            _line(decisions, header)

            for index, (delays, work) in enumerate(zip(loads, study_plans)):
                order = list(records)
                rng.shuffle(order)
                for policy in order:
                    config = offline[policy] if policy in offline else states[policy]["config"]
                    data = trial("E07", work, config, delays, window=index, policy=policy)
                    data["decision_ms"] = 0
                    if policy in ("rule", "tuned"):
                        start = perf_counter_ns()
                        decision = _decide(policy, states[policy], data["measurement"], header)
                        data["decision_ms"] = (perf_counter_ns() - start) / 1e6
                        _line(
                            decisions,
                            {
                                "policy": policy,
                                "window": index,
                                "state": states[policy],
                                "measurement": data["measurement"],
                                "decision": decision,
                                "decision_ms": data["decision_ms"],
                            },
                        )
                        states[policy] = decision["next_state"]
                    records[policy].append(data)

    results = {
        p: _aggregate(items, age_ms, calibration_ms if p == "tuned" else 0)
        for p, items in records.items()
    }
    hindsight = {baseline: results["fixed"], **{p: results[p] for p in offline}}
    feasible = [p for p in hindsight if hindsight[p]["meets_age_budget"]]
    best = max(feasible, key=lambda p: hindsight[p]["episodes_per_s"], default=None)
    for p in ("rule", "tuned"):
        results[p]["met_target"] = (
            results[p]["meets_age_budget"]
            and results[p]["total_ms"] <= results["fixed"]["total_ms"]
        )
    summary = {
        "arm": arm,
        "workers": workers,
        "seed": seed,
        "corpus_sha256": header["corpus_sha256"],
        "transport": pool.info,
        "grid": grid,
        "startup_ms": startup_ms,
        "warmup_ms": warm["elapsed_ms"],
        "age_ms": age_ms,
        "synthetic_bandwidth_mbps_per_worker": bandwidth_mbps,
        "held_out_delays_ms": loads,
        "delay_sweep": diagnostics,
        "decisions_verified": replay(out),
        "best_offline_fixed": best,
        "serial_fit": _serial_fit(header["calibration"], row_bytes),
        "policies": {p: results[p] for p in POLICIES},
        "offline": hindsight,
    }
    with (out / "comparison.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary
