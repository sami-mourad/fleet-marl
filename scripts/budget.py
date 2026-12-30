"""Calibrate a bounded local variant of the POGEMA QMIX benchmark on CPU or CUDA."""

import argparse
import copy
import hashlib
import math
import os
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import online, profile, records
from fleetbench.collector import collect_batch
from fleetbench.learner import LR, WIDTH
from fleetbench.world import Task, validate
from scripts import navigation, qmix_probe


def candidates(reference):
    if (reference["batch"], reference["rnn"], reference["learning_rate"]) != (32, 256, 0.001):
        raise ValueError("recipe no longer matches benchmark")
    return [
        ("recipe", 32, 256, 0.001),
        ("progress", 32, WIDTH, LR),
        ("progress", 16, WIDTH, LR),
        ("progress", 8, WIDTH, LR),
        ("spatial", 16, WIDTH, LR),
    ]


def transport_plan(row_bytes, mbps, sender_ms, hold_ms, local_ms, reserve_ms, budget_ms=40):
    """Single outstanding delivery, bounded bandwidth and overhead supplied by caller."""
    if (
        not all(
            math.isfinite(v) and v >= 0
            for v in [row_bytes, mbps, sender_ms, hold_ms, local_ms, reserve_ms, budget_ms]
        )
        or min(mbps, row_bytes, budget_ms) <= 0
    ):
        raise ValueError("invalid transport assumption")
    choices = []
    for k in (1, 2, 4, 8):
        size = row_bytes * k
        wire_ms = 8 * size / (1000 * mbps)
        total = wire_ms + sender_ms + hold_ms + local_ms + reserve_ms
        choices.append(
            {
                "episodes": k,
                "payload_bytes": size,
                "wire_ms": wire_ms,
                "estimated_ms": total,
                "fits": total <= budget_ms,
            }
        )
    return {
        "assumptions": {
            "mbps": mbps,
            "sender_ms": sender_ms,
            "hold_ms": hold_ms,
            "local_ms": local_ms,
            "reserve_ms": reserve_ms,
            "budget_ms": budget_ms,
            "credits": 1,
        },
        "choices": choices,
        "largest_model_fit": max((r["episodes"] for r in choices if r["fits"]), default=None),
    }


def forecast(entry, seconds, memory_mib, steps=512):
    """Serial training forecast. No extrapolation from GPU hours in a paper."""
    if not all(math.isfinite(x) and x > 0 for x in [seconds, memory_mib, steps]):
        raise ValueError("invalid operating limit")
    prefill = max(16, entry["batch"]) - 1
    setup = entry["init_ms"] + entry["cold_ms"] + prefill * entry["single_ms"]
    cadence = entry["update_ms"]["p95"] + entry["wave_ms"]["p95"] / 4
    if cadence <= 0 or not math.isfinite(cadence):
        raise ValueError("invalid measured cost")
    need = 10 + 1.5 * (setup + steps * cadence) / 1000
    headroom = (seconds - 10) * 1000 / 1.5 - setup
    allowed = max(0, int(headroom / cadence) // 4 * 4)
    peak = entry["cuda_peak_bytes"] if entry["device"] == "cuda" else entry["host_rss_sample_bytes"]
    memory_ok = peak is not None and peak <= memory_mib * 2**20
    return {
        "requested_updates": steps,
        "forecast_with_reserve_s": need,
        "max_updates_by_clock_rounded_to_wave": allowed,
        "memory_observed_fit": memory_ok,
        "admit": memory_ok and need <= seconds,
    }


def probe(t, corpus, spec, seed, device, repeats):
    arm, batch, width, lr = spec
    # Frozen real replay. Shaping and replay sampling are outside learner timing.
    rows = qmix_probe.train_batch(t, corpus[:batch], "base" if arm == "recipe" else "progress")
    if device.type == "cuda":
        # A fresh worker can see a GPU before PyTorch initializes its allocator.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    before = clock()
    if arm == "spatial":
        learner = navigation.model(t, seed, device, True)
    else:
        learner = qmix_probe.make_learner(t, seed, device, arm)
    actor = copy.deepcopy(learner.actor).cpu().eval()
    init = (clock() - before) / 1e6
    durations = []
    for _ in range(repeats + 1):
        before = clock()
        stats = learner.update(rows)
        durations.append((clock() - before) / 1e6)
    waves = []
    for n in [1, 4, 4, 4, 4]:
        keys = [(i, 4010 + i, learner.steps) for i in range(n)]
        before = clock()
        actor.load_state_dict(learner.actor.state_dict())
        fresh, _ = collect_batch(t, actor, keys, 0.25)
        elapsed = (clock() - before) / 1e6
        validate(t, fresh, keys, "train")
        waves.append(elapsed)
    return {
        "arm": arm,
        "batch": batch,
        "rnn": width,
        "learning_rate": lr,
        "device": device.type,
        "actual_row_bytes": t.dtype().itemsize,
        "sampled_ticks_per_update": stats["sampled_ticks"],
        "input_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "actor_parameters": sum(p.numel() for p in actor.parameters()),
        "actor_state_bytes": sum(p.numel() * p.element_size() for p in actor.state_dict().values()),
        "init_ms": init,
        "cold_ms": durations[0],
        "warm_times_ms": durations[1:],
        "update_ms": records.tails(durations[1:]),
        "single_ms": waves[0],
        "wave_times_ms": waves[1:],
        "wave_ms": records.tails(waves[1:]),
        "host_rss_sample_bytes": psutil.Process().memory_info().rss,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }


def calibrate(a):
    reference = records.read(ROOT / "benchmarks/pogema.json")
    t = Task()
    device = profile.resolve(a.device)
    keys = [(i, 6000 + i, 0) for i in range(32)]
    data, _ = collect_batch(t, None, keys, 0, teacher=True)
    validate(t, data, keys, "train")
    rows = []
    for spec in candidates(reference):
        paired = []
        for d in dict.fromkeys([torch.device("cpu"), device]):
            entry = probe(t, data, spec, a.seed, d, a.repeats)
            entry["plan"] = forecast(entry, a.seconds, a.memory_mib, a.steps)
            paired.append(entry)
            print(
                d,
                spec[:2],
                "warm p95 ms",
                round(entry["update_ms"]["p95"], 2),
                "budget fit",
                entry["plan"]["admit"],
                flush=True,
            )
        if len({p["input_sha256"] for p in paired}) != 1:
            raise ValueError("matched training work changed across devices")
        rows.extend(paired)
    accepted = [e for e in rows if e["device"] == a.device and e["plan"]["admit"]]
    return {
        "paper": reference,
        "hardware": profile.describe(device),
        "training_budget_s": a.seconds,
        "memory_mib": a.memory_mib,
        "fresh_worlds": 4,
        "agents": t.agents,
        "horizon": t.horizon,
        "replay_payload_bytes": t.dtype().itemsize * online.CAPACITY,
        "transport_model": transport_plan(
            t.dtype().itemsize, a.mbps, a.sender_ms, a.hold_ms, a.local_ms, a.reserve_ms
        ),
        "first_admitted_in_recipe_order": [accepted[0]["arm"], accepted[0]["batch"]]
        if accepted
        else None,
        "profiles": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument(
        "--seconds", type=int, default=90, help="forecast allowance for a future training run"
    )
    p.add_argument("--memory-mib", type=int, default=2048)
    p.add_argument("--mbps", type=float, default=85)
    p.add_argument("--sender-ms", type=float, default=11)
    p.add_argument("--hold-ms", type=float, default=9)
    p.add_argument("--local-ms", type=float, default=2)
    p.add_argument("--reserve-ms", type=float, default=4)
    a = p.parse_args()
    if (
        not 2 <= a.repeats <= 100
        or not 4 <= a.steps <= 2048
        or a.steps % 4
        or not 0 <= a.seed < 2**31
    ):
        p.error("invalid repeats, step cap or seed")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=False)
    start = clock()
    records.write(
        a.out / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "command": ["python", "scripts/budget.py", *sys.argv[1:]],
            "scripts": {
                s: records.sha(ROOT / "scripts" / s)
                for s in ["budget.py", "navigation.py", "qmix_probe.py", "spatial.py"]
            },
            "reference_sha256": records.sha(ROOT / "benchmarks/pogema.json"),
        },
    )
    result = calibrate(a)
    records.write(a.out / "budget.json", result)
    records.write(
        a.out / "manifest.json", {"elapsed_ns": clock() - start, "files": records.artifacts(a.out)}
    )


if __name__ == "__main__":
    main()
