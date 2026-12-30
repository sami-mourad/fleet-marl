"""Repeat the matched pipeline study with smaller live deliveries."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns as clock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import profile, records
from fleetbench.world import Task
from scripts import pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--k", type=int, choices=(1, 2), default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--waves", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    a = p.parse_args()
    if (
        not 2 <= a.waves <= 120
        or not 0 <= min(a.seeds) <= max(a.seeds) < 2**31
        or len(a.seeds) != len(set(a.seeds))
    ):
        p.error("use 2 to 120 waves and distinct non-negative seeds below 2^31")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = clock()
    task = Task()
    a.out.mkdir(parents=True, exist_ok=False)
    # The scalar control, preallocated slot size and discarded warm-up stay unchanged.
    pipeline.MODES = {
        name: (arm, min(k, a.k), overlap) for name, (arm, k, overlap) in pipeline.MODES.items()
    }
    records.write(
        a.out / "run.json",
        {
            "command": ["python", "scripts/pipeline_size.py", *sys.argv[1:]],
            "modes": pipeline.MODES,
            "task": asdict(task),
            "script": records.sha(Path(__file__)),
            "pipeline": records.sha(Path(pipeline.__file__)),
            "machine": records.machine(),
            "source": records.source_hashes(),
            "versions": records.packages(),
        },
    )
    try:
        device = profile.resolve(a.device)
        records.write(a.out / "device.json", profile.describe(device))
        report = pipeline.run(a.out, task, a.seeds, a.waves, device, False)
        records.write(a.out / "pipeline.json", {"k": a.k, **report})
    except BaseException as exc:
        records.write(a.out / "failure.json", {"error": type(exc).__name__, "detail": str(exc)})
        raise
    records.write(
        a.out / "manifest.json",
        {
            "elapsed_ns": clock() - start,
            "files": records.artifacts(a.out),
        },
    )
    print(
        "PS pipeline delivery p95 in ms",
        [r["delivery_age_ms"]["p95"] for r in report["trials"] if r["mode"] == "parallel_async"],
    )


if __name__ == "__main__":
    main()
