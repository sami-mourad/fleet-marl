"""A single Colab or Linux CPU/CUDA session with a deadline and a durable evidence ZIP."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.power import PowerMeter
from scripts.scale import _verify, export_runs, run_until


def commands(job, runs, device, steps, seed):
    common = ["--device", device, "--seed", str(seed), "--steps", str(steps)]
    if job == "profile":
        return []
    if job == "pipeline":
        return [
            [
                "pipeline_size.py",
                runs / "pipeline",
                "--device",
                device,
                "--k",
                "2",
                "--waves",
                "6",
                "--seeds",
                str(seed),
            ]
        ]
    if job == "spatial":
        train = ["navigation.py", runs / "train", *common]
    elif job in ("progress", "recipe"):
        train = [
            "qmix_probe.py",
            runs / "train",
            *common,
            "--batch",
            "16" if job == "progress" else "32",
            "--worlds",
            "4",
            "--arm",
            job,
            "--eval-n",
            "100",
            "--save",
        ]
    else:
        raise ValueError("invalid job")
    return [train] + [
        ["deploy.py", runs / ("dispatch-" + d), "--device", d, "--from-run", runs / "train"]
        for d in dict.fromkeys(("cpu", device))
    ]


def permitted(job, report, device, remaining):
    if job == "profile":
        return False
    if job == "pipeline":
        return remaining >= 30
    batch = 32 if job == "recipe" else 16
    [row] = [
        p for p in report["profiles"] if (p["arm"], p["batch"], p["device"]) == (job, batch, device)
    ]
    return row["plan"]["admit"] and row["plan"]["forecast_with_reserve_s"] + 15 <= remaining


def session(runs, archive, *, device, seconds, job, steps=512, seed=10, worker=None, power=False):
    if (
        device not in ("cuda", "cpu")
        or not 60 <= seconds <= 600
        or steps % 4
        or not 4 <= steps <= 512
        or not 0 <= seed < 2**31
    ):
        raise ValueError("invalid session, check device, 60–600 s budget, seed and 4–512 step cap")
    runs, archive = runs.resolve(), archive.resolve()
    plan = commands(job, runs, device, steps, seed)
    if archive.exists() or (
        runs.exists() and any(p.name != "source.sha256" for p in runs.iterdir())
    ):
        raise FileExistsError("choose an unused run folder and ZIP")
    runs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env.update(
        PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    start = time.monotonic()
    deadline = start + seconds - 10
    receipt = {
        "job": job,
        "device": device,
        "steps": steps,
        "seed": seed,
        "budget_s": seconds,
        "status": "incomplete",
        "completed": {},
    }
    py = sys.executable

    def run(command):
        task, dest, *args = command
        print("Running", task, flush=True)
        elapsed = run_until(
            [py, "-B", "scripts/" + task, str(dest), *map(str, args)], deadline, env
        )
        _verify(dest)
        receipt["completed"][dest.name] = elapsed

    try:
        if worker is not None:
            receipt["setup_s"] = run_until(
                [sys.executable, "scripts/colab_setup.py", str(worker), device], deadline, env
            )
            py = str(worker / "bin/python")
        with PowerMeter(runs / "power.json", enabled=power and device == "cuda"):
            run(
                [
                    "budget.py",
                    runs / "budget",
                    "--device",
                    device,
                    "--seed",
                    seed,
                    "--steps",
                    steps,
                    "--seconds",
                    max(1, int(deadline - time.monotonic())),
                ]
            )
            report = json.loads((runs / "budget" / "budget.json").read_text())
            if not plan:
                receipt["status"] = "profiled"
            elif not permitted(job, report, device, deadline - time.monotonic()):
                receipt["status"] = "profiled only, job exceeds observed limits or reserve"
            else:
                for command in plan:
                    run(command)
                receipt["status"] = "completed"
                if (runs / "train").exists():
                    result = json.loads((runs / "train" / "training.json").read_text())
                    receipt["validation"] = {
                        key: result["validation"][key] for key in ("n", "all", "individuals")
                    }
    except BaseException as exc:
        receipt["error"] = type(exc).__name__
        raise
    finally:
        receipt["before_packaging_s"] = time.monotonic() - start
        (runs / "session.json").write_text(json.dumps(receipt, indent=2))
        print(receipt, flush=True)
        print("Evidence ZIP SHA-256", export_runs(runs, archive), flush=True)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--job", choices=["profile", "progress", "recipe", "spatial", "pipeline"], default="profile"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--power", action="store_true")
    opts = p.parse_args()
    session(
        opts.out,
        opts.out.with_name(opts.out.name + ".zip"),
        device=opts.device,
        seconds=opts.seconds,
        job=opts.job,
        steps=opts.steps,
        seed=opts.seed,
        power=opts.power,
    )
