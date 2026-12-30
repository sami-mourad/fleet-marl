"""CPU interventions after a matched QMIX checkpoint. Only training and validation data."""

import argparse
import copy
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.learner import GAMMA, SYNC_EVERY
from scripts import collapse
from scripts import qmix_probe as probe
from scripts.boot_bound import clip_bootstrap
from scripts.value_probe import fixed_probe

START, STOP = 512, 1200
CAP, BATCH, WAVE = 256, 16, 4
SEEDS = (10, 11, 12)
SNAPS = (512, 552, 600, 644, 680, 720, 768, 960, 1200)
FRESH = (512, 720, 1200)
PLAN = ROOT / "docs/ablation-plan.md"


@dataclass(frozen=True)
class Arm:
    data: str = "live"
    target: str = "hard50"
    scale: float = 1.0
    bounded: bool = False


ARMS = {
    "control": Arm(),
    "fixed_target": Arm("tape", "hold"),
    "fixed_off": Arm("tape", "hard50", 0),
    "fixed_both": Arm("tape", "hold", 0),
    "static": Arm("static"),
    "static_target": Arm("static", "hold"),
    "static_off": Arm("static", "hard50", 0),
    "static_both": Arm("static", "hold", 0),
    "retain": Arm("retain"),
    "behavior": Arm("behavior"),
    "hold": Arm(target="hold"),
    "fast": Arm(target="hard10"),
    "slow": Arm(target="hard200"),
    "smooth": Arm(target="ema"),
    "off": Arm(scale=0),
    "half": Arm(scale=0.5),
    "bound": Arm(bounded=True),
}


def sha(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def code_receipt():
    return {
        f: records.sha(ROOT / "scripts" / f)
        for f in ("ablate.py", "boot_bound.py", "value_probe.py", "qmix_probe.py", "collapse.py")
    }


def load(source, seed):
    start, end = (source / f"progress-{seed}-{s}" for s in (START, STOP))
    for p in (start, end):
        if not records.verify(p)["source_matches"]:
            raise ValueError("source mismatch")
    first = records.read(start / "training.json")
    plan = first["plan"]
    collapse.check_plan(plan, seed)
    last = records.read(end / "training.json")
    if (
        last["initial_step"] != START
        or last["steps"] != STOP
        or last["plan"] != plan
        or plan["target_every"] != SYNC_EVERY
        or plan["capacity"] != CAP
        or plan["gamma"] != GAMMA
    ):
        raise ValueError("incompatible continuation")
    t = probe.Task()
    model = probe.make_learner(t, seed, "cpu", "progress")
    replay = probe.Replay(t, seed, plan["prefill"], WAVE)
    probe.restore(start / "checkpoint.pt", plan, model, replay)
    if model.steps != START or model.digest() != first["digest"] or replay.ticks < 10000:
        raise ValueError("wrong fork")
    with (end / "events.jsonl").open() as f:
        updates = {e["step"]: e for e in map(json.loads, f) if e["kind"] == "update"}
    if list(updates) != list(range(START + 1, STOP + 1)):
        raise ValueError("missing updates")
    return model, replay, first, last, updates, records.read(end / "checkpoint.json")["state"]


def reward(t, raw, scale):
    if scale == 0:
        return raw
    if scale == 1:
        return probe.train_batch(t, raw, "progress")
    phi = probe.potential(t, raw)
    batch = raw.copy()
    batch["reward"] += (scale * (GAMMA * phi[:, 1:] - phi[:, :-1])) * raw["valid"]
    return batch


def update(model, batch, mode):
    """Keep the original loss and optimizer. Override only the post-step target update."""
    step = model.steps + 1
    if mode not in ("hard50", "hard10", "hard200", "hold", "ema"):
        raise ValueError("unknown target")
    sync = mode.startswith("hard") and step % int(mode[4:]) == 0
    automatic = step % SYNC_EVERY == 0
    keep = mode == "ema" or (automatic and not sync)
    if keep:
        old = copy.deepcopy(model.target.state_dict())
    stats = model.update(batch)
    if keep and automatic:
        model.target.load_state_dict(old)
    if mode == "ema":
        with torch.no_grad():
            for lag, current in zip(
                model.target.parameters(), model.online.parameters(), strict=True
            ):
                lag.lerp_(current, 2 / 51)
    elif sync and not automatic:
        model.target.load_state_dict(model.online.state_dict())
    return {**stats, "target_copy": sync}


def assess(model, actor, rows, step, stream, scale):
    actor.load_state_dict(model.actor.state_dict())
    diagnostic = fixed_probe(model, rows, scale=scale)
    scores = {}
    for group, (split, first) in collapse.GROUPS.items():
        if group == "fresh" and step not in FRESH:
            continue
        keys = [(i, first + i, step) for i in range(100)]
        data, _ = probe.collect_batch(model.task, actor, keys, 0, split)
        probe.validate(model.task, data, keys, split)
        cases = [collapse.outcome(r) for r in data]
        collapse.line(stream, {"step": step, "group": group, "cases": cases})
        scores[group] = collapse.score(cases)
    return {"actor": probe.actor_hash(actor), "probe": diagnostic, **scores}


def read_tape(root, seed, arm, model):
    if arm.data != "tape":
        return None
    folder = root / f"control-{seed}"
    if not records.verify(folder)["source_matches"]:
        raise ValueError("control source mismatch")
    report = records.read(folder / "result.json")
    if report["initial"] != model.digest() or report["seed"] != seed or report["name"] != "control":
        raise ValueError("unmatched control")
    with np.load(folder / "experience.npz", allow_pickle=False) as f:
        rows = f["rows"]
    if len(rows) != STOP - START or sha(rows) != report["experience"]:
        raise ValueError("invalid experience tape")
    return rows


def train(source, root, seed, name):
    arm = ARMS[name]
    task = probe.Task()
    out = root / f"{name}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    model, replay, first, last, ref, final_state = load(source, seed)
    initial = model.digest()
    tape = read_tape(root, seed, arm, model)
    origin = replay.count
    frozen = replay.read(np.arange(origin - CAP, origin))
    diagnostics = frozen[np.arange(0, CAP, 8)]
    collector = copy.deepcopy(model.actor).eval()
    evaluator = copy.deepcopy(collector)
    history = np.empty(CAP + STOP - START, dtype=task.dtype())
    history[:CAP] = frozen
    records.write(
        out / "run.json",
        {
            "source": records.source_hashes(),
            "scripts": code_receipt(),
            "plan_sha256": records.sha(PLAN),
            "machine": records.machine(),
            "versions": records.packages(),
            "seed": seed,
            "name": name,
            "arm": asdict(arm),
            "probe_sha256": sha(diagnostics),
            "first_episode": origin,
            "steps": SNAPS,
            "initial": initial,
            "checkpoint": first["actor_sha256"],
        },
    )
    curve = {}
    with (out / "updates.jsonl").open("x") as log, (out / "evaluations.jsonl").open("x") as scores:
        curve[START] = assess(model, evaluator, diagnostics, START, scores, 1.0)
        if curve[START]["val"]["teams"] != first["validation"]["all"]:
            raise ValueError("fork score mismatch")
        while model.steps < STOP:
            offset = model.steps - START
            if arm.data not in ("static", "tape"):
                if arm.data != "behavior":
                    collector.load_state_dict(model.actor.state_dict())
                policy = probe.actor_hash(collector)
                keys = replay.expected(replay.count, WAVE)
                if arm.data == "behavior":
                    keys = [(i, s, START) for i, s, _ in keys]
                rows, _ = probe.collect_batch(task, collector, keys, 0.05)
                if arm.data == "behavior":
                    probe.validate(task, rows, keys, "train")
            elif arm.data == "tape":
                rows = tape[offset : offset + WAVE]
                policy = "recorded"
            for i in range(offset, offset + WAVE):
                step = START + i + 1
                base = ref[step]
                if arm.data != "static":
                    row = rows[i - offset]
                    if arm.data == "behavior":
                        # True behavior version stays at 512. This branch uses history below.
                        replay.count += 1
                    else:
                        replay.append(row, policy)
                    history[CAP + i] = row
                if arm.data == "retain":
                    offsets = replay.rng.choice(CAP + i + 1, BATCH, replace=False)
                    raw = history[offsets]
                else:
                    ids = replay.sample(BATCH)
                    offsets = ids - (replay.count - CAP)
                    if (offsets + origin + i + 1 - CAP).tolist() != base["ids"]:
                        raise ValueError("relative draw mismatch")
                    if arm.data == "static":
                        raw = frozen[offsets]
                    elif arm.data == "behavior":
                        raw = history[i + 1 + offsets]
                    else:
                        raw = replay.read(ids)
                batch = reward(task, raw, arm.scale)
                if arm.data == "tape" and sha(reward(task, raw, 1)) != base["consumed"]:
                    raise ValueError("recorded history differs")
                if arm.bounded:
                    with clip_bootstrap(model, raw, scale=arm.scale) as counts:
                        stats = update(model, batch, arm.target)
                else:
                    counts = {}
                    stats = update(model, batch, arm.target)
                e = {
                    **stats,
                    **counts,
                    "ids": raw["episode"].tolist(),
                    "consumed": sha(batch),
                    "raw": sha(raw),
                    "old": int((raw["episode"] < origin).sum()),
                    "arrivals": int(raw["arrived"].sum()),
                    "progress_sum": float(batch["reward"].sum() - raw["reward"].sum()),
                    "train_ticks": replay.ticks if arm.data not in ("static", "behavior") else None,
                }
                if name == "control":
                    collapse.check_update(e, base, "control")
                collapse.line(log, e)
            if model.steps in SNAPS:
                curve[model.steps] = assess(
                    model, evaluator, diagnostics, model.steps, scores, arm.scale
                )
                log.flush()
                scores.flush()
    if name == "control":
        state = probe.state_digest(
            {"plan": first["plan"], "learner": model.state_dict(), "replay": replay.state_dict()}
        )
        if model.digest() != last["digest"] or state != final_state:
            raise ValueError("original terminal state mismatch")
        np.savez_compressed(out / "experience.npz", rows=history[CAP:])
    torch.save(model.actor.state_dict(), out / "actor.pt")
    result = {
        "seed": seed,
        "name": name,
        "initial": initial,
        "digest": model.digest(),
        "experience": None if arm.data == "static" else sha(history[CAP:]),
        "curve": curve,
        "seconds": perf_counter() - start,
    }
    records.write(out / "result.json", result)
    records.write(out / "manifest.json", {"files": records.artifacts(out)})
    print(
        name,
        seed,
        [
            (step, r["val"]["teams"], r["val"]["arrivals"])
            for step, r in curve.items()
            if step in (600, 720, 1200)
        ],
        round(result["seconds"], 2),
        flush=True,
    )


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    a = p.parse_args()
    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=init
    ) as pool:
        for block in (["control"], [k for k in ARMS if k != "control"]):
            runs = [
                pool.submit(train, a.source, a.out, seed, k)
                for k in block
                if k in a.arms
                for seed in a.seeds
            ]
            for future in runs:
                future.result()


if __name__ == "__main__":
    main()
