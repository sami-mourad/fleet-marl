"""Paired explorations from saved progress checkpoints. Never evaluates the test split."""

import argparse
import copy
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records
from scripts import qmix_probe as probe

SEEDS = (10, 11, 12)
START, STOP = 512, 1200
FLOORS = {"control": 0.05, "explore": 0.30}
GROUPS = {"val": ("val", 1000), "fresh": ("train", 3000)}
SNAPSHOTS = (START, 600, 720, 840, 960, 1080, STOP)
N = 100


def outcome(row):
    active = row["valid"][:, None] & row["alive"][:-1]
    counts = np.bincount(row["action"][active], minlength=5).tolist()
    return {"seed": int(row["seed"]), "actions": counts, **probe.online._outcome(row)}


def score(cases):
    actions = np.array([c["actions"] for c in cases]).sum(axis=0).tolist()
    decisions = sum(c["decisions"] for c in cases)
    blocked = sum(c["blocked"] for c in cases)
    if decisions <= 0 or decisions != sum(actions) or blocked + actions[0] > decisions:
        raise ValueError("Invalid active-decision counts")
    return {
        "scenarios": len(cases),
        "teams": sum(c["csr"] for c in cases),
        "arrivals": sum(c["arrivals"] for c in cases),
        "actions": actions,
        "decisions": decisions,
        "blocked": blocked,
        "blocked_fraction": blocked / decisions,
        "wait_fraction": actions[0] / decisions,
        "move_fraction": (decisions - actions[0] - blocked) / decisions,
    }


def line(stream, record):
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def evaluate(task, actor, steps, stream):
    scores = {}
    for group, (split, first) in GROUPS.items():
        keys = [(i, first + i, steps) for i in range(N)]
        rows, _ = probe.collect_batch(task, actor, keys, 0.0, split)
        probe.validate(task, rows, keys, split)
        cases = [outcome(r) for r in rows]
        line(
            stream,
            {
                "kind": "evaluation",
                "step": steps,
                "group": group,
                "actor": probe.actor_hash(actor),
                "cases": cases,
            },
        )
        scores[group] = score(cases)
    return scores


def check_plan(plan, seed):
    required = {
        "seed": seed,
        "arm": "progress",
        "worlds": 4,
        "batch": 16,
        "device": "cpu",
        "script": records.sha(Path(probe.__file__)),
        "source": probe.state_digest(records.source_hashes()),
        "torch": str(torch.__version__),
        "decay": 10000,
        "prefill": 15,
    }
    if any(plan[k] != v for k, v in required.items()) or probe.Task(**plan["task"]) != probe.Task():
        raise ValueError("Incompatible checkpoint or training schedule")


def check_update(row, baseline, name):
    keys = ["step", "ids"]
    if name == "control":
        keys += ["train_ticks", "consumed", "loss", "abs_td", "grad_norm", "sampled_ticks"]
    if any(row[k] != baseline[k] for k in keys):
        raise ValueError(f"{name} diverged from prescribed work at step {row['step']}")


def branch(path, stream, plan, name, reference, original):
    seed, task = plan["seed"], probe.Task(**plan["task"])
    learner = probe.make_learner(task, seed, "cpu", "progress")
    replay = probe.Replay(task, seed, plan["prefill"], plan["worlds"])
    probe.restore(path, plan, learner, replay)
    if learner.steps != START or replay.ticks < plan["decay"]:
        raise ValueError("Need step 512 after the exploration decay")
    actor = copy.deepcopy(learner.actor).cpu().eval()
    curve = {str(START): evaluate(task, actor, START, stream)}
    while learner.steps < STOP:
        actor.load_state_dict(learner.actor.state_dict())
        policy = probe.actor_hash(actor)
        keys = replay.expected(replay.count, replay.worlds)
        epsilon = max(FLOORS[name], 1 - replay.ticks / plan["decay"])
        rows, _ = probe.collect_batch(task, actor, keys, epsilon)
        for row in rows:
            replay.append(row, policy)
            ids = replay.sample(plan["batch"])
            batch = probe.train_batch(task, replay.read(ids), "progress")
            event = {
                "kind": "update",
                "actor": policy,
                "epsilon": epsilon,
                "episode": int(row["episode"]),
                "scenario": int(row["seed"]),
                "episode_score": outcome(row),
                "train_ticks": replay.ticks,
                "ids": ids.tolist(),
                "consumed": hashlib.sha256(batch.tobytes()).hexdigest(),
                **learner.update(batch),
            }
            check_update(event, reference[learner.steps], name)
            line(stream, event)
        if learner.steps in SNAPSHOTS:
            actor.load_state_dict(learner.actor.state_dict())
            curve[str(learner.steps)] = evaluate(task, actor, learner.steps, stream)
            stream.flush()
    digest = learner.digest()
    state = probe.state_digest(
        {"plan": plan, "learner": learner.state_dict(), "replay": replay.state_dict()}
    )
    if name == "control" and (digest != original["digest"] or state != original["state"]):
        raise ValueError("Control failed to reproduce the learner or full replay state")
    return {
        "curve": curve,
        "ticks": replay.ticks,
        "digest": digest,
        "state": state,
        "floor": FLOORS[name],
        "actor": probe.actor_hash(actor),
    }


def worker(source, out, seed):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    first, last = [source / f"progress-{seed}-{step}" for step in (START, STOP)]
    for path in (first, last):
        if not records.verify(path)["source_matches"]:
            raise ValueError("Training source mismatch")
    plan = records.read(first / "training.json")["plan"]
    check_plan(plan, seed)
    saved = records.read(last / "training.json")
    if saved["plan"] != plan or saved["initial_step"] != START or saved["steps"] != STOP:
        raise ValueError("Mismatched continuation")
    original = {"state": records.read(last / "checkpoint.json")["state"], "digest": saved["digest"]}
    with (last / "events.jsonl").open(encoding="utf8") as log:
        reference = {e["step"]: e for e in map(json.loads, log) if e["kind"] == "update"}
    if len(reference) != STOP - START:
        raise ValueError("Truncated continuation")
    results = {}
    for name in FLOORS:
        with (out / f"{seed}-{name}.jsonl").open("x", encoding="utf8") as stream:
            results[name] = branch(first / "checkpoint.pt", stream, plan, name, reference, original)
        print(seed, name, results[name]["curve"][str(STOP)], flush=True)
    return {"initial": records.read(first / "checkpoint.json"), "expected": original, **results}


def audit(out, data):
    for seed, branches in data.items():
        if branches["control"]["curve"][str(START)] != branches["explore"]["curve"][str(START)]:
            raise ValueError("Initial evaluation mismatch")
        if any(branches["control"][k] != v for k, v in branches["expected"].items()):
            raise ValueError("Control digest mismatch")
        paired = None
        for name, floor in FLOORS.items():
            events, curve = [], {}
            with (out / f"{seed}-{name}.jsonl").open(encoding="utf8") as stream:
                for e in map(json.loads, stream):
                    if e["kind"] == "evaluation":
                        group = e["group"]
                        first = GROUPS[group][1]
                        if [r["seed"] for r in e["cases"]] != list(range(first, first + N)):
                            raise ValueError("Evaluation plan mismatch")
                        curve.setdefault(str(e["step"]), {})[group] = score(e["cases"])
                    elif e["kind"] == "update" and e["epsilon"] == floor:
                        events.append((e["step"], e["episode"], e["scenario"], e["ids"]))
                    else:
                        raise ValueError("Unexpected event or exploration floor")
            if [e[0] for e in events] != list(range(START + 1, STOP + 1)):
                raise ValueError("Update gap")
            if paired is not None and paired != events:
                raise ValueError("Scenario or replay draw mismatch")
            if curve != branches[name]["curve"]:
                raise ValueError("Evaluation record mismatch")
            paired = events
    return {
        "paired_updates": len(data) * (STOP - START),
        "verified_control_states": len(data),
        "matched": ["sample IDs", "episode IDs", "scenario seeds", "initial scores"],
        "test_split_opened": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.verify:
        print(records.verify(a.out))
        report = audit(a.out, records.read(a.out / "summary.json"))
        if report != records.read(a.out / "validation.json"):
            raise ValueError("Audit differs")
        print(report)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    records.write(
        a.out / "run.json",
        {
            "source": records.source_hashes(),
            "script": records.sha(Path(__file__)),
            "probe": records.sha(Path(probe.__file__)),
            "seeds": SEEDS,
            "jobs": a.jobs,
            "steps": SNAPSHOTS,
            "floors": FLOORS,
            "groups": GROUPS,
            "count": N,
            "machine": records.machine(),
            "versions": records.packages(),
        },
    )
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as executor:
        tasks = {s: executor.submit(worker, a.source, a.out, s) for s in SEEDS}
        data = {str(s): t.result() for s, t in tasks.items()}
    records.write(a.out / "summary.json", data)
    records.write(a.out / "validation.json", audit(a.out, data))
    records.write(a.out / "manifest.json", {"files": records.artifacts(a.out)})


if __name__ == "__main__":
    main()
