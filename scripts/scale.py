"""Budgeted, matched QMIX device probe. Training is opt-in and runs in bounded chunks."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPEATS = 8
PILOT = 120
MAX_SECONDS = 600


def run_until(command, deadline, env=None):
    """Limit the lifetime of a child and its process group, including compiler helpers."""
    if time.monotonic() >= deadline:
        raise TimeoutError("no time left to start a worker")
    start = time.monotonic()
    with subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True) as child:
        try:
            code = child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except BaseException:
            # Reap this invocation only. Partial outputs retain their incomplete status.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)
    return time.monotonic() - start


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(folder):
    expected = _read(folder / "manifest.json")["files"]
    actual = {
        p.relative_to(folder).as_posix(): _sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "manifest.json"
    }
    if actual != expected or "run.json" not in actual:
        raise ValueError(f"missing, extra or changed evidence in {folder}")


def export_runs(runs, archive):
    """Export only run artifacts. Keep partial logs for diagnosis, exclude unfinished weights."""
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as output:
        for path in sorted(runs.rglob("*")):
            if path.is_symlink():
                raise ValueError("refusing to archive a symlink")
            if not path.is_file() or path.suffix not in {
                ".json",
                ".jsonl",
                ".csv",
                ".txt",
                ".sha256",
                ".pt",
            }:
                continue
            if path.suffix == ".pt":
                if not (path.parent / "manifest.json").exists():
                    continue
                _verify(path.parent)
            output.write(path, Path("runs") / path.relative_to(runs))
    return _sha(archive)


def _probe(folder, device, args, deadline):
    elapsed = run_until(
        [
            sys.executable,
            "-B",
            "-m",
            "fleetbench",
            "profile",
            str(folder),
            "--seed",
            str(args.seed),
            "--device",
            device,
            "--batches",
            str(args.batch),
            "--repeats",
            str(REPEATS),
        ],
        deadline,
    )
    _verify(folder)
    profile = _read(folder / "profile.json")
    identity = _read(folder / "device.json")
    actual = identity["device"].split(":")[0]
    if actual != ("xla" if device == "tpu" else device) or (
        device == "tpu" and identity.get("hardware") != "TPU"
    ):
        raise ValueError("unexpected hardware")
    [sample] = profile["candidates"]
    if sample["batch"] != args.batch or len(sample["events"]) != REPEATS + 1:
        raise ValueError("unexpected probe work")
    durations = [e["ms"] for e in sample["events"]]
    return {
        "hardware": identity,
        "corpus": _read(folder / "corpus.json")["sha256"],
        "batch": sample["batch"],
        "ticks": [e["sampled_ticks"] for e in sample["events"]],
        "elapsed_s": elapsed,
        "overhead_s": max(0, elapsed - sum(durations) / 1000),
        "cold_ms": sample["cold_ms"],
        "warm_ms": sample["warm_ms"],
        "warm_ticks_per_s": sample["ticks_per_s"],
        "cuda_peak_bytes": sample["cuda_peak_bytes"],
        "host_rss_bytes": sample["rss_max_sample"],
    }


def estimate(probe, steps, chunks=1):
    """Estimate learner cost with one process start per chunk. Excludes online rollouts."""
    return (
        chunks * (probe["overhead_s"] + probe["cold_ms"] / 1000)
        + (steps - chunks) * probe["warm_ms"]["p95"] / 1000
    )


def compare(cpu, requested, steps):
    if any(cpu[k] != requested[k] for k in ("corpus", "batch", "ticks")):
        raise ValueError("corpus, batch size or sampled work changed across devices")
    chunks = 1 + int(steps > PILOT)
    cpu_s, device_s = estimate(cpu, steps, chunks), estimate(requested, steps, chunks)
    return {
        "cpu_estimate_s": cpu_s,
        "device_estimate_s": device_s,
        "warm_rate_ratio": requested["warm_ticks_per_s"] / cpu["warm_ticks_per_s"],
        "projected_ratio": cpu_s / device_s,
        "prefer_accelerator": device_s < 0.9 * cpu_s,
    }


def _train(folder, args, steps, deadline, resume=None):
    command = [
        sys.executable,
        "-B",
        "scripts/qmix_probe.py",
        str(folder),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--arm",
        args.arm,
        "--worlds",
        str(args.worlds),
        "--steps",
        str(steps),
        "--batch",
        str(args.batch),
        "--save",
    ]
    if resume:
        command.extend(["--resume", str(resume)])
    elapsed = run_until(command, deadline)
    _verify(folder)
    result = _read(folder / "training.json")
    if (
        result["steps"] != steps
        or result["initial_step"] != (PILOT if resume else 0)
        or any(result["plan"][k] != getattr(args, k) for k in ("seed", "arm", "worlds", "batch"))
        or not all((folder / f"checkpoint.{ext}").is_file() for ext in ("pt", "json"))
        or _read(folder / "checkpoint.json")["sha256"] != _sha(folder / "checkpoint.pt")
    ):
        raise ValueError("incomplete training, incompatible plan or invalid checkpoint")
    return {
        "initial_step": result["initial_step"],
        "steps": steps,
        "ticks": result["ticks"],
        "wall_s": elapsed,
        "accepted_updates_per_s": (steps - result["initial_step"]) / elapsed,
        "validation": {
            k: result["validation"][k] for k in ("n", "all", "individuals", "csr", "isr")
        },
    }


def _study(args, report, deadline):
    probes = report["profiles"]
    for device in dict.fromkeys(("cpu", args.device)):
        print(f"Profiling {device}, batch {args.batch}", flush=True)
        probes[device] = _probe(args.out / device, device, args, deadline)
    selected = probes[args.device]
    verdict = compare(probes["cpu"], selected, args.steps)
    report["comparison"] = verdict
    if not args.train:
        return "probe only"
    if args.device != "cpu" and not verdict["prefer_accelerator"] and not args.allow_slower:
        return "CPU preferred at this budget"
    pilot_steps = min(args.steps, PILOT)
    if 1.5 * estimate(selected, pilot_steps) + 10 > deadline - time.monotonic():
        return "insufficient budget for pilot"
    pilot = args.out / "pilot"
    report["pilot"] = _train(pilot, args, pilot_steps, deadline)
    if args.steps > pilot_steps:
        # Include measured simulation, validation and checkpoint costs in the second gate.
        remaining = args.steps - pilot_steps
        cost = max(estimate(selected, remaining), report["pilot"]["wall_s"] * remaining / PILOT)
        if 1.5 * cost + 10 > deadline - time.monotonic():
            return "pilot saved, insufficient budget for extension"
        report["extension"] = _train(
            args.out / "extension", args, args.steps, deadline, pilot / "checkpoint.pt"
        )
    return "training completed"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda", "tpu"], required=True)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--steps", type=int, default=512, help="cumulative planned updates")
    p.add_argument("--worlds", type=int, choices=[1, 4, 8], default=4)
    p.add_argument("--batch", type=int, choices=[8, 16, 32], default=16)
    p.add_argument("--arm", choices=["base", "progress"], default="base")
    p.add_argument("--train", action="store_true")
    p.add_argument("--allow-slower", action="store_true", help="allow a slower hardware trial")
    args = p.parse_args(argv)
    if not 1 <= args.seconds <= MAX_SECONDS:
        p.error("seconds must be in [1, 600]")
    if not 8 <= args.steps <= 2048 or args.steps % args.worlds:
        p.error("steps must be in [8, 2048] and a multiple of worlds")
    if not 0 <= args.seed < 2**31 or args.allow_slower and not args.train:
        p.error("use a valid seed and only set --allow-slower with --train")
    return args


def main(args):
    start = time.monotonic()
    if Path.cwd() != ROOT:
        args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "config": {k: v for k, v in vars(args).items() if k != "out"},
        "profiles": {},
        "status": "interrupted",
    }
    try:
        report["status"] = _study(args, report, start + args.seconds)
    except (TimeoutError, subprocess.TimeoutExpired):
        report["status"] = "time limit reached"
        raise
    except (subprocess.CalledProcessError, ValueError, OSError, KeyError) as exc:
        report["status"] = f"failed ({type(exc).__name__})"
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - start
        with (args.out / "scale.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(parse())
