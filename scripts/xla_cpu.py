"""Exercise the XLA graph locally on CPU and expose host fallbacks. No TPU required."""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench.learner import Learner
from fleetbench.profile import resolve
from fleetbench.records import artifacts, machine, packages, source_hashes, write
from fleetbench.study import corpus
from fleetbench.world import Task


def run(task, rows, device):
    learner = Learner(task, 7, device)
    initial = learner.digest()
    observed = []
    for _ in range(3):
        start = perf_counter()
        result = learner.update(rows)
        result.update(
            wall_ms=1000 * (perf_counter() - start), rss=psutil.Process().memory_info().rss
        )
        observed.append(result)
    final = learner.digest()
    if initial == final:
        raise ValueError("learner state did not change")
    return {"initial": initial, "final": final, "updates": observed}


def main(out):
    os.environ["PJRT_DEVICE"] = "CPU"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import torch_xla
    import torch_xla.runtime as xr
    from torch_xla.debug import metrics

    device = torch_xla.device()
    if xr.device_type() != "CPU" or device.type != "xla":
        raise RuntimeError("Requires XLA CPU backend")
    try:
        resolve("tpu")
    except RuntimeError as exc:
        if "expected a TPU runtime" not in str(exc):
            raise
    else:
        raise RuntimeError("TPU check accepted a CPU device")
    task = Task()
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    write(
        out / "run.json",
        {
            "command": ["python", "scripts/xla_cpu.py", str(out)],
            "source": source_hashes(),
            "machine": machine(),
            "versions": packages(),
            "row_bytes": task.dtype().itemsize,
        },
    )
    try:
        rows = corpus(task, 7, 2)
        native = run(task, rows, torch.device("cpu"))
        metrics.clear_all()
        xla = run(task, rows, device)
        if native["initial"] != xla["initial"]:
            raise ValueError("initial state differs")
        delta = max(abs(a["loss"] - b["loss"]) for a, b in zip(native["updates"], xla["updates"]))
        counters = {
            k: metrics.counter_value(k) for k in metrics.counter_names() if k.startswith("aten::")
        }
        summary = {
            "invocation": ["python", "scripts/xla_cpu.py", str(out)],
            "backend": xr.device_type(),
            "device": str(device),
            "seed": 7,
            "tpu_guard": "rejected CPU",
            "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
            "batch": len(rows),
            "native": native,
            "xla": xla,
            "max_loss_delta": delta,
            "fallback_counters": counters,
            "compile_calls": (metrics.metric_data("CompileTime") or [0])[0],
            "execute_calls": (metrics.metric_data("ExecuteTime") or [0])[0],
        }
        write(out / "xla-summary.json", summary)
        (out / "xla-metrics.txt").write_text(metrics.metrics_report(), encoding="utf8")
        print("Maximum absolute loss difference", delta)
        print("Host fallback counters", counters)
    except Exception as exc:
        write(out / "failure.json", {"detail": str(exc)})
        raise
    write(
        out / "manifest.json",
        {"files": artifacts(out), "elapsed_ns": int(1e9 * (perf_counter() - start))},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
