"""Command line for reproducible local studies and isolated Colab workers."""

import argparse
import json
import os
import sys
from pathlib import Path


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name, help_text in [
        ("verify", "verify an output directory, optionally compare resumed training"),
        ("train", "online recurrent QMIX and optional test split"),
        ("bench", "paired replay transport with noop and learner consumers"),
        ("live", "matched live rollout barriers and learner updates"),
        ("tune", "delay sweep and constrained delivery controller comparison"),
        ("profile", "synchronized optimiser latency and memory sweep"),
    ]:
        p = commands.add_parser(name, help=help_text, allow_abbrev=False)
        p.add_argument("out", type=Path)
        if name == "verify":
            p.add_argument("--against", type=Path, help="uninterrupted training directory")
            continue
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--agents", type=int, default=4, choices=(1, 4))
        p.add_argument("--stage", type=int, default=1, choices=(0, 1, 2))
        if name != "tune":
            p.add_argument("--device", choices=["cpu", "cuda", "tpu"], default="cpu")
        if name in ("train", "bench", "live"):
            p.add_argument("--updates", type=int, default=5 if name == "live" else 120)
        if name == "train":
            p.add_argument(
                "--heldout", action="store_true", help="score final frozen actor on test scenarios"
            )
            p.add_argument("--tick-budget", type=int)
            p.add_argument("--resume", type=Path)
            p.add_argument("--checkpoint-at", type=int, default=37)
        if name in ("bench", "live", "tune"):
            p.add_argument("--workers", type=int, default=1)
        arms = ["L", "P", "PS", "R", "RS"]
        if name in ("bench", "live"):
            p.add_argument("--arms", choices=arms, nargs="+", default=["L", "P"])
            p.add_argument("--k", type=int, default=4, help="episodes per delivery")
            p.add_argument("--q", type=int, default=1, help="credits per worker")
            p.add_argument("--warmup", type=int, default=1 if name == "live" else 10)
            p.add_argument(
                "--replicates", type=int, default=1, help="paired seeds starting at --seed"
            )
        if name == "tune":
            p.add_argument("--arm", choices=arms, default="P")
            p.add_argument("--age-ms", type=float, default=40)
            p.add_argument("--slot-mib", type=float, default=16)
            p.add_argument("--episodes", type=int, default=32)
            p.add_argument("--windows", type=int, default=3)
            p.add_argument("--bandwidth-mbps", type=float)
        if name == "profile":
            p.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16])
            p.add_argument("--repeats", type=int, default=20)
            p.add_argument("--latency-ms", type=float, default=50)
            p.add_argument("--memory-mib", type=float, default=1024)
            p.add_argument("--trace", action="store_true")
    return parser.parse_args(argv)


def main():
    a = parse(sys.argv[1:])
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from . import profile, records
    from .world import Task

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.operation == "verify":
        summary = records.verify(a.out)
        if a.against:
            summary.update(records.compare_resume(a.against, a.out))
        print(json.dumps(summary, indent=2))
        return
    task = Task(agents=a.agents, stage=a.stage)
    with records.recording(a.out, task):
        if not 0 <= a.seed <= 2**31 - 1:
            raise ValueError("seed must be in [0, 2^31)")
        device = profile.resolve(getattr(a, "device", "cpu"))
        if device.type != "xla":
            torch.use_deterministic_algorithms(True)
        records.write(a.out / "device.json", profile.describe(device))
        if a.operation == "train":
            from . import online

            result = online.run(
                a.out,
                task,
                a.seed,
                a.updates,
                device,
                a.resume,
                a.checkpoint_at,
                a.heldout,
                a.tick_budget,
            )
            summary = {
                k: result[k]
                for k in ["steps", "ticks", "digest", "validation", "heldout", "checkpoint"]
            }
        elif a.operation in ("bench", "live"):
            from . import study

            result = study.run(
                a.out,
                task,
                a.seed,
                a.arms,
                a.workers,
                a.k,
                a.q,
                a.updates,
                a.warmup,
                device,
                a.replicates,
                live=a.operation == "live",
            )
            summary = {"runs": len(result["runs"]), "paired": result["paired"]}
        else:
            from .study import corpus, digest

            data = corpus(task, a.seed)
            records.write(
                a.out / "corpus.json",
                {"seed": a.seed, "sha256": digest(data), "size": len(data), "split": "train"},
            )
            if a.operation == "tune":
                from . import adaptive

                result = adaptive.run(
                    a.out,
                    task,
                    data,
                    a.arm,
                    a.workers,
                    a.seed,
                    age_ms=a.age_ms,
                    slot_mib=a.slot_mib,
                    episodes=a.episodes,
                    windows=a.windows,
                    bandwidth_mbps=a.bandwidth_mbps,
                )
                summary = {
                    p: {
                        k: v
                        for k, v in x.items()
                        if k
                        in ["worst_window_p95_ms", "episodes_per_s", "calibration_ms", "met_target"]
                    }
                    for p, x in result["policies"].items()
                }
            else:
                result = profile.run(
                    a.out,
                    task,
                    a.seed,
                    data,
                    device,
                    a.batches,
                    a.repeats,
                    a.latency_ms,
                    a.memory_mib,
                    a.trace,
                )
                summary = {
                    "largest_observed_fit": result["largest_observed_fit"],
                    "p95_ms": {r["batch"]: r["warm_ms"]["p95"] for r in result["candidates"]},
                }
    print(json.dumps(dict(out=str(a.out), **summary), indent=2))


if __name__ == "__main__":
    main()
