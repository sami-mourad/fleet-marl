"""Descriptive, synchronized learner profiling. Never silently substitutes a device."""

import math
import os
from time import perf_counter_ns as clock

import psutil
import torch

from .learner import Learner
from .records import tails, write


def resolve(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Choose --device cpu for the portable control.")
        return torch.device("cuda:0")
    if name == "tpu":
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        import torch_xla
        import torch_xla.runtime as xr

        device = torch_xla.device()
        if device.type != "xla" or xr.device_type() != "TPU":
            raise RuntimeError("expected a TPU runtime")
        return device
    if name != "cpu":
        raise ValueError(name)
    return torch.device(name)


def describe(device):
    if device.type == "cuda":
        info = torch.cuda.get_device_properties(device)
        return {
            "device": str(device),
            "model": info.name,
            "cuda": torch.version.cuda,
            "bytes": info.total_memory,
        }
    if device.type == "xla":
        import torch_xla.runtime as xr

        return {"device": str(device), "hardware": xr.device_type(), "devices_used": 1}
    return {"device": "cpu"}


def run(out, task, seed, data, device, batches, repeats, latency_ms, memory_mib, trace):
    """Independent candidate runs. Measure a real optimiser step at every size."""
    if (
        not batches
        or len(set(batches)) != len(batches)
        or min(batches) < 1
        or max(batches) > len(data)
        or repeats < 2
        or not all(math.isfinite(v) and v > 0 for v in [latency_ms, memory_mib])
    ):
        raise ValueError("use distinct feasible sizes, at least two repeats and positive budgets")
    results = []
    process = psutil.Process()
    for b in sorted(batches):
        rows = data[:b]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = clock()
        learner = Learner(task, seed, device)
        init = clock()
        events = []
        for i in range(1 + repeats):
            before = clock()
            stats = learner.update(rows)
            elapsed = (clock() - before) / 1e6
            events.append(dict(ms=elapsed, rss_bytes=process.memory_info().rss, **stats))
        wall = tails(e["ms"] for e in events[1:])
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        sampled = max(e["rss_bytes"] for e in events)
        # CPU RSS is a sampled process footprint. TPU device memory is not inferred from it.
        observed = peak if peak is not None else sampled
        within = wall["p95"] <= latency_ms and observed <= memory_mib * 2**20
        results.append(
            {
                "batch": b,
                "init_ms": (init - start) / 1e6,
                "cold_ms": events[0]["ms"],
                "warm_ms": wall,
                "events": events,
                "cuda_peak_bytes": peak,
                "rss_max_sample": sampled,
                "meets_observed_limits": within,
                "ticks_per_s": 1000
                * sum(e["sampled_ticks"] for e in events[1:])
                / sum(e["ms"] for e in events[1:]),
            }
        )
        del learner
    if device.type == "xla":
        from torch_xla.debug import metrics

        (out / "xla-metrics.txt").write_text(metrics.metrics_report(), encoding="utf8")
    elif trace:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        learner = Learner(task, seed, device)
        sample = data[: max(batches)]
        learner.update(sample)
        with torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=True
        ) as prof:
            learner.update(sample)
        prof.export_chrome_trace(str(out / "update.trace.json"))
        (out / "operators.txt").write_text(
            prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30), encoding="utf8"
        )
    summary = dict(
        **describe(device),
        limits={"p95_ms": latency_ms, "memory_mib": memory_mib},
        memory_metric="cuda_peak_bytes" if device.type == "cuda" else "rss_max_sample",
        largest_observed_fit=max(
            (r["batch"] for r in results if r["meets_observed_limits"]), default=None
        ),
        candidates=results,
    )
    write(out / "profile.json", summary)
    return summary
