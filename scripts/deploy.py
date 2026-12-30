"""Measure host observation to host action payload for a verified POGEMA actor."""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import profile, records
from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import Actor
from fleetbench.world import Task
from scripts import spatial
from scripts.qmix_probe import WideActor


def load_actor(folder):
    folder = Path(folder)
    if not records.verify(folder)["source_matches"]:
        raise ValueError("training source mismatch")
    run = records.read(folder / "run.json")
    for name, expected in run.get("scripts", {}).items():
        if Path(name).name != name or records.sha(Path(__file__).with_name(name)) != expected:
            raise ValueError("training script mismatch")
    if run.get("script", records.sha(Path(__file__).with_name("qmix_probe.py"))) != records.sha(
        Path(__file__).with_name("qmix_probe.py")
    ):
        raise ValueError("probe script mismatch")
    result = records.read(folder / "training.json")
    arm = result["plan"]["arm"]
    if arm in ("spatial", "geometry"):
        actor = spatial.Actor(Task(), peers=arm == "spatial")
        weights = torch.load(folder / "actor.pt", weights_only=True, map_location="cpu")
    else:
        actor = (WideActor if arm == "recipe" else Actor)(Task())
        full = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
        if full["plan"] != result["plan"]:
            raise ValueError("checkpoint configuration mismatch")
        weights = {
            k.removeprefix("actor."): v
            for k, v in full["learner"]["online"].items()
            if k.startswith("actor.")
        }
    actor.load_state_dict(weights)
    if actor_hash(actor) != result["actor_sha256"]:
        raise ValueError("exported policy mismatch")
    return actor.eval()


def bracket(samples, deadline):
    """Stop claiming a usable prefix after the first observed miss at p95."""
    last = None
    for row in samples:
        if row["warm_ms"]["p95"] > deadline:
            return {"largest_passing_prefix": last, "first_failure": row["worlds"]}
        last = row["worlds"]
    return {"largest_passing_prefix": last, "first_failure": None}


@torch.inference_mode()
def measure(actor, device, sizes, repeats=96, deadline=40.0):
    """Fixed recorded inputs. Larger batches tile the same 16 independent source worlds."""
    if (
        not sizes
        or sorted(set(sizes)) != sizes
        or min(sizes) < 1
        or max(sizes) > 4096
        or not 24 <= repeats <= 512
        or not np.isfinite(deadline)
        or deadline <= 0
    ):
        raise ValueError("invalid sweep or timing bounds")
    t = Task()
    keys = [(j, 4000 + j, 0) for j in range(16)]
    rows, _ = collect_batch(t, actor, keys, 0, "train")
    recorded = hashlib.sha256(rows.tobytes()).hexdigest()
    actor = actor.to(device)
    samples = []
    for count in sizes:
        idx = np.arange(count) % len(rows)
        hidden = None
        durations = []
        different = live_count = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for cycle in range(-1, repeats):
            step = max(cycle, 0) % t.horizon
            if step == 0:
                hidden = None
            # Sensor formatting and gathering the observation tape happen outside the timer.
            obs = rows["obs"][idx, step].copy()
            prev = (
                rows["action"][idx, step - 1].astype("int64")
                if step
                else np.full((count, t.agents), 5, dtype="int64")
            )
            active = rows["alive"][idx, step].copy()
            start = clock()
            q, hidden = actor.tick(
                torch.from_numpy(obs).to(device), torch.from_numpy(prev).to(device), hidden
            )
            valid = q.isfinite().all() & hidden.isfinite().all()
            moves = q.argmax(-1).masked_fill(~torch.from_numpy(active).to(device), 0).byte()
            payload = moves.cpu().numpy().tobytes()
            if not valid.item():
                raise FloatingPointError("nonfinite actor response")
            durations.append((clock() - start) / 1e6)
            if cycle >= 0:
                different += int(
                    (
                        (
                            np.frombuffer(payload, dtype=np.uint8).reshape(active.shape)
                            != rows["action"][idx, step]
                        )
                        & active
                    ).sum()
                )
                live_count += int(active.sum())
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        samples.append(
            {
                "worlds": count,
                "agent_slots": count * t.agents,
                "active_decisions": live_count,
                "disagreements_vs_cpu_tape": different,
                "input_bytes": obs.nbytes + prev.nbytes + active.nbytes,
                "output_bytes": len(payload),
                "cold_shape_ms": durations[0],
                "warm_ms": records.tails(durations[1:]),
                "times_ms": durations[1:],
                "late": sum(x > deadline for x in durations[1:]),
                "cuda_peak_bytes": peak,
            }
        )
        if samples[-1]["warm_ms"]["p95"] > deadline:
            break
    return {
        "corpus_sha256": recorded,
        "p95_budget_ms": deadline,
        "samples": samples,
        **bracket(samples, deadline),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--from-run", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--sizes", type=int, nargs="+", default=[1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096]
    )
    p.add_argument("--repeats", type=int, default=96)
    p.add_argument("--deadline-ms", type=float, default=40)
    a = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True, exist_ok=False)
    start = clock()
    actor = load_actor(a.from_run)
    source = records.read(a.from_run / "training.json")
    device = profile.resolve(a.device)
    info = {
        "source": records.source_hashes(),
        "machine": records.machine(),
        "versions": records.packages(),
        "command": ["python", "scripts/deploy.py", *sys.argv[1:]],
        "script": records.sha(Path(__file__)),
        "training_manifest_sha256": records.sha(a.from_run / "manifest.json"),
        "plan": source["plan"],
        "step": source["steps"],
        "actor": actor_hash(actor),
        "parameters": sum(p.numel() for p in actor.parameters()),
        "hardware": profile.describe(device),
    }
    records.write(a.out / "run.json", info)
    torch.save(actor.state_dict(), a.out / "policy.pt")
    actor.load_state_dict(torch.load(a.out / "policy.pt", weights_only=True, map_location="cpu"))
    if actor_hash(actor) != info["actor"]:
        raise ValueError("export failed to round trip")
    result = measure(actor, device, a.sizes, a.repeats, a.deadline_ms)
    records.write(a.out / "dispatch.json", result)
    records.write(
        a.out / "manifest.json", {"elapsed_ns": clock() - start, "files": records.artifacts(a.out)}
    )
    print(
        "Last passing batch, first failing batch in worlds",
        result["largest_passing_prefix"],
        result["first_failure"],
    )


if __name__ == "__main__":
    main()
