"""Closed-loop action histories from two frozen QMIX checkpoints on validation only."""

import argparse
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import online, records
from fleetbench.collector import collect_batch
from fleetbench.world import MOVES, Task, validate
from scripts.deploy import load_actor
from scripts.diagnose_team import distances, joint_routes

MODES = ("normal", "reset_hidden", "start_token", "reset_both")
STEPS = (512, 1200)
SEEDS = (10, 11, 12)
TASK = Task()
distance_map = lru_cache(maxsize=81)(distances)


class HistoryProbe:
    """Change only recurrent policy inputs. Environment dynamics always use executed actions."""

    def __init__(self, actor, mode):
        if mode not in MODES:
            raise ValueError("unknown history intervention")
        self.actor, self.mode = actor, mode

    def tick(self, obs, prev, hidden):
        if self.mode in ("reset_hidden", "reset_both"):
            hidden = None
        if self.mode in ("start_token", "reset_both"):
            prev = torch.full_like(prev, 5)
        return self.actor.tick(obs, prev, hidden)


def period(path):
    """Shortest nonconstant period with at least three complete cycles at the tail."""
    for p in range(2, (len(path) - 1) // 3 + 1):
        tail = path[-(3 * p + 1) :]
        if tail[p:] == tail[:-p] and any(x != tail[0] for x in tail):
            return p
    return 0


def action_counts(route, start, stop):
    actions, events = route["actions"], route["events"]
    path, remaining = route["path"], route["distances"]
    d = distance_map(tuple(route["goal"]))
    c = Counter()
    for t in range(start, min(stop, len(actions))):
        c["active"] += 1
        event, action = events[t], actions[t]
        c[event] += 1
        target = tuple(path[t] + MOVES[action])
        attempted = d.get(target, float("inf")) < remaining[t]
        gain = remaining[t] - remaining[t + 1]
        c["intended_toward"] += int(attempted)
        c["toward"] += int(gain > 0)
        c["away"] += int(gain < 0)
        c["gain"] += gain
        if t and events[t - 1] == "move":
            c["after_move"] += 1
            if event == "move" and path[t + 1] == path[t - 1]:
                c["reverse"] += 1
        if remaining[t] == 1:
            c["one_away"] += 1
            c["goal_attempt"] += int(attempted)
            c["arrived"] += int(gain > 0)
    return c


def summarize(routes):
    out = Counter()
    windows = {k: Counter() for k in ("first", "early", "middle", "late", "all")}
    for r in routes:
        out["routes"] += 1
        out["arrivals"] += int(r["arrival"] is not None)
        out["net_progress"] += r["progress"]
        if r["arrival"] is None:
            p = period(r["path"])
            out["stalled_4"] += int(r["static_suffix"] >= 4)
            out["cycle_2"] += int(p == 2)
            out["cycle_longer"] += int(p > 2)
        for key, a, b in (("first", 0, 1), ("early", 0, 6), ("middle", 6, 12), ("late", 12, 24)):
            c = action_counts(r, a, b)
            windows[key].update(c)
            if key != "first":
                windows["all"].update(c)
    if windows["all"]["gain"] != out["net_progress"]:
        raise ValueError("inconsistent trajectory progress")
    return {**out, "windows": windows}


def run(folder, step, seed, stream):
    actor = load_actor(folder)
    ref = records.read(folder / "training.json")
    if ref["steps"] != step or ref["plan"]["arm"] != "progress" or ref["plan"]["seed"] != seed:
        raise ValueError("unexpected frozen policy")
    keys = [(j, 1000 + j, step) for j in range(100)]
    first = None
    results = {}
    for mode in MODES:
        rows, _ = collect_batch(TASK, HistoryProbe(actor, mode), keys, 0.0, "val")
        validate(TASK, rows, keys, split="val")
        if mode == "normal":
            cases = [{"seed": int(r["seed"]), **online._outcome(r)} for r in rows]
            if cases != ref["validation"]["cases"]:
                raise ValueError("baseline no longer matches validation")
            first = rows["action"][:, 0].copy()
        if not np.array_equal(first, rows["action"][:, 0]):
            raise ValueError("first action changed before history was available")
        routes = []
        for row in rows:
            for r in joint_routes(row):
                routes.append(r)
                stream.write(
                    json.dumps(
                        {"seed": seed, "step": step, "mode": mode, **r}, separators=(",", ":")
                    )
                    + "\n"
                )
        results[mode] = {"teams": int(rows["terminal"].sum()), **summarize(routes)}
    return {"actor_sha256": ref["actor_sha256"], "modes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with records.recording(args.out, TASK):
        report = {
            "split": "val",
            "scenarios": [1000, 1099],
            "checkpoints": {},
            "scripts": {
                f: records.sha(Path(__file__).with_name(f))
                for f in ("route_drift.py", "deploy.py", "diagnose_team.py")
            },
        }
        with (args.out / "routes.jsonl").open("x") as stream:
            for step in STEPS:
                for seed in SEEDS:
                    key = f"progress-{seed}-{step}"
                    report["checkpoints"][key] = run(args.extension / key, step, seed, stream)
                    stream.flush()
        records.write(args.out / "summary.json", report)


if __name__ == "__main__":
    main()
