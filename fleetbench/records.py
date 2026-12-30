"""Immutable run directories, integrity receipts and a restart comparison."""

import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import pogema
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def tails(values):
    x = list(values)
    if not x:
        raise ValueError("empty timing series")
    p = np.percentile(x, [50, 95, 99]).tolist()
    return {"n": len(x), "p50": p[0], "p95": p[1], "p99": p[2], "maximum": max(x)}


def machine():
    cpu = platform.processor() or None
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    shm = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
    return {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "ram_bytes": psutil.virtual_memory().total,
        "shm_bytes": shm.total if shm else None,
        "shm_available": shm.free if shm else None,
    }


def source_hashes():
    return {
        str(p.relative_to(ROOT).as_posix()): sha(p)
        for folder in ["fleetbench", "snapshot"]
        for p in sorted((ROOT / folder).rglob("*.py"))
    }


def packages():
    versions = {"pogema": pogema.__version__}
    for name in [
        "torch",
        "torch-xla",
        "libtpu",
        "numpy",
        "gymnasium",
        "pydantic",
        "psutil",
        "ray",
        "grpcio",
    ]:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return versions


def artifacts(out):
    return {
        p.relative_to(out).as_posix(): sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p != out / "manifest.json"
    }


@contextmanager
def recording(out, task):
    out.mkdir(parents=True, exist_ok=False)
    start = clock()
    versions = packages()
    write(
        out / "run.json",
        {
            "schema": 1,
            "command": ["python", "-m", "fleetbench", *sys.argv[1:]],
            "task": asdict(task),
            "task_sha256": hashlib.sha256(
                json.dumps(asdict(task), sort_keys=True).encode()
            ).hexdigest(),
            "row_bytes": task.dtype().itemsize,
            "source": source_hashes(),
            "machine": machine(),
            "versions": versions,
            "dependency_sha256": hashlib.sha256(
                json.dumps(versions, sort_keys=True).encode()
            ).hexdigest(),
            "simulator": Path(pogema.__file__).resolve().relative_to(ROOT).as_posix(),
        },
    )
    try:
        yield
    except BaseException as exc:
        write(
            out / "failure.json",
            {"error": type(exc).__name__, "detail": str(exc), "elapsed_ns": clock() - start},
        )
        raise
    write(out / "manifest.json", {"elapsed_ns": clock() - start, "files": artifacts(out)})


def verify(out):
    listed = read(out / "manifest.json")["files"]
    if listed != artifacts(out) or "run.json" not in listed:
        raise ValueError("missing, modified or unlisted artifact")
    result = {
        "verified": len(listed),
        "source_matches": read(out / "run.json")["source"] == source_hashes(),
    }
    if "decisions.jsonl" in listed:
        from .adaptive import replay

        result["decisions"] = replay(out)
    if "comparison.json" in listed and "runs" in read(out / "comparison.json"):
        from .study import compare

        summary = read(out / "comparison.json")
        if compare(summary["runs"]) != summary["paired"]:
            raise ValueError("paired results changed")
    return result


def compare_resume(full, resumed):
    def updates(path, after):
        with (path / "events.jsonl").open(encoding="utf8") as stream:
            return [
                {k: v for k, v in r.items() if k not in ("elapsed_ns", "update_ns")}
                for r in map(json.loads, stream)
                if r["kind"] == "update" and r["step"] > after
            ]

    for path in (full, resumed):
        verify(path)
    a, b = (read(p / "training.json") for p in (full, resumed))
    step = b["initial_step"]
    keys = ["steps", "ticks", "digest", "state_sha256", "actor_sha256", "plan_sha256", "validation"]
    left, right = updates(full, step), updates(resumed, step)
    if (
        not 0 < step < b["steps"]
        or a["initial_step"] != 0
        or any(a[k] != b[k] for k in keys)
        or left != right
        or len(left) != a["steps"] - step
    ):
        raise ValueError("restart diverged or trajectories do not cover the comparison")
    return {
        "resumed_at": step,
        "matched_updates": len(right),
        "first_ids": right[0]["ids"],
        "final_state": b["state_sha256"],
    }
