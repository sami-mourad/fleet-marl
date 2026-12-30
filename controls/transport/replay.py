"""Paired replay on one CPU. Python 3.11+. No employer code or assets."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import struct
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def ledger(seed=41, count=120, batch=32):
    rng = random.Random(seed)
    data = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(512)]
    plan = [[rng.randrange(len(data)) for _ in range(batch)] for _ in range(count)]
    return data, plan, digest([data, plan])


def checkpoint(path, state):
    payload = {"state": state, "sha256": digest(state)}
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def restore(path, experiment):
    item = json.loads(path.read_text(encoding="utf-8"))
    state = item["state"]
    if digest(state) != item["sha256"] or state["experiment"] != experiment:
        raise ValueError("Checkpoint does not match the recorded work")
    return state


def run(work, mode, start=None, stop=None):
    data, plan, experiment = work
    if mode not in {"direct", "wire"}:
        raise ValueError(mode)
    s = (
        dict(start)
        if start is not None
        else {
            "experiment": experiment,
            "next_batch": 0,
            "w": 0.0,
            "momentum": 0.0,
            "samples": 0,
        }
    )
    end = len(plan) if stop is None else stop
    if s["experiment"] != experiment or not 0 <= s["next_batch"] <= end <= len(plan):
        raise ValueError("Invalid cursor or ledger")
    io = learn = volume = 0
    pack = struct.Struct("<dd")
    for i in range(s["next_batch"], end):
        t = time.perf_counter_ns()
        rows = [data[j] for j in plan[i]]
        if mode == "wire":
            payload = b"".join(pack.pack(*r) for r in rows)
            volume += len(payload)
            rows = list(pack.iter_unpack(payload))
        u = time.perf_counter_ns()
        # Deterministic scalar regression with momentum. Same order for both paths.
        grad = sum((s["w"] * x - y) * x for x, y in rows) / len(rows)
        s["momentum"] = 0.9 * s["momentum"] + grad
        s["w"] -= 0.01 * s["momentum"]
        s["next_batch"] = i + 1
        s["samples"] += len(rows)
        io += u - t
        learn += time.perf_counter_ns() - u
    return s, {"fetch_ns": io, "update_ns": learn, "encoded_bytes": volume}


def experiment():
    work = ledger()
    expected, _ = run(work, "direct")
    results = []
    for rep in range(8):
        for mode in ("wire", "direct") if rep % 2 else ("direct", "wire"):
            state, obs = run(work, mode)
            if state != expected:
                raise RuntimeError("A benchmark arm changed the work")
            results.append(dict(replicate=rep, mode=mode, **obs))
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "state.json"
        checkpoint(p, run(work, "wire", stop=37)[0])
        actual, _ = run(work, "wire", start=restore(p, work[2]))
        if actual != expected:
            raise RuntimeError("Resume mismatch")
    return {
        "platform": platform.system(),
        "python": platform.python_version(),
        "seed": 41,
        "task": "scalar regression, 120 updates, 32 samples per update",
        "matched_state": digest(actual),
        "resumed_at": 37,
        "resume_equal": actual == expected,
        "medians_fetch_ns": {
            m: median(r["fetch_ns"] for r in results if r["mode"] == m)
            for m in ("direct", "wire")
        },
        "timings": results,
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
