"""Audit the published CPU experiment from archived receipts, without starting Ray."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records, study
from fleetbench.world import Task
from scripts.report import ARMS, controls


def block(folder, live):
    info = records.read(folder / "comparison.json")
    task = Task(**records.read(folder / "run.json")["task"])
    plans = records.read(folder / "plans.json")
    schedule = {p["seed"]: p["plan"] for p in plans}
    labels = ["live"] if live else ["learner", "noop"]
    expected = {(s, a, c) for s in range(7, 12) for a in ARMS for c in labels}

    def key(r):
        return r["seed"], r["arm"], r["consumer"]

    runs = {key(r): r for r in info["runs"]}
    if set(runs) != expected or len(plans) != 5:
        raise ValueError("pilot matrix incomplete")
    events = defaultdict(list)
    paths = Counter()
    with (folder / "events.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            events[key(row)].append(row)
    if set(events) != expected:
        raise ValueError("missing trial log")
    data = {}
    if not live:
        for item in plans:
            s = item["seed"]
            data[s] = study.corpus(task, s)
            if study.digest(data[s]) != item["corpus_sha256"]:
                raise ValueError(f"unable to reproduce seed {s} corpus")
    for k, trial in runs.items():
        seed, arm, consumer = k
        work = trial["work"]
        rows = events[k]
        plan = schedule[seed]
        if (
            len(rows) != (5 if live else 120)
            or [e["ids"] for e in rows] != plan
            or work["plan"] != study.state_digest(plan)
            or work["loss_sha256"] != study.state_digest([e.get("loss") for e in rows])
        ):
            raise ValueError(f"plan or loss trace mismatch {k}")
        consumed = hashlib.sha256()
        for i, e in enumerate(rows):
            if e["index"] != i or e["warmup"] != (i < info["warmup_rounds"]):
                raise ValueError(f"round mismatch {k} {i}")
            if not live:
                batch = data[seed][e["ids"]]
                consumed.update(batch.tobytes())
            cursor = 0
            for d in sorted(e["deliveries"], key=lambda r: r["offset"]):
                if (
                    d["offset"] != cursor
                    or d["nbytes"] != d["k"] * task.dtype().itemsize
                    or d["age_ms"] != (d["ack_ns"] - d["submit_ns"]) / 1e6
                ):
                    raise ValueError(f"bad delivery {k} {i}")
                end = cursor + d["k"]
                if not live and d["digest"] != study.digest(batch[cursor:end]):
                    raise ValueError(f"bad replay bytes {k} {i}")
                if live and (d["policy"] != e["actor_sha256"] or e["version"] != i):
                    raise ValueError(f"policy mismatch {k} {i}")
                if arm in ("R", "RS"):
                    paths[f"{arm}/{d['ray_return']}"] += 1
                cursor = end
            if cursor != len(e["ids"]):
                raise ValueError("missing payload")
        if not live and consumed.hexdigest() != work["consumed"]:
            raise ValueError(f"consumed stream mismatch {k}")
        timed = rows[info["warmup_rounds"] :]
        count = {
            "noop": sum(len(e["ids"]) for e in timed),
            "learner": len(timed),
            "live": sum(e["ticks"] for e in timed),
        }[consumer]
        if not math.isclose(
            1000 * count / sum(e["total_ms"] for e in timed), trial["rate"], rel_tol=1e-12
        ):
            raise ValueError(f"rate mismatch {k}")
    return {
        "runs": len(runs),
        "records": sum(map(len, events.values())),
        "perturbations": 0 if live else controls(plans),
        "ray_paths": dict(paths),
        "paired": {
            label: {key: pair for key, pair in data.items() if key in ("PS/P", "RS/R")}
            for label, data in info["paired"].items()
        },
    }


def audit(base):
    checks = {}
    for file in sorted(base.rglob("manifest.json")):
        check = records.verify(file.parent)
        if not check["source_matches"]:
            raise ValueError(f"source differs at {file.parent}")
        checks[file.parent.relative_to(base).as_posix()] = check
    needed = {"cpu", "solo", "team", "resumed", "tune", "limited", "replay", "live", "xla-cpu"}
    needed.update(
        f"validation/{task}-{seed}"
        for task in ("solo", "shelf-solo", "open-four", "team")
        for seed in (7, 8, 9)
    )
    if set(checks) != needed:
        raise ValueError(f"CPU receipt set differs by {set(checks) ^ needed}")
    return {
        "verified": checks,
        "restart": records.compare_resume(base / "team", base / "resumed"),
        "replay": block(base / "replay", False),
        "live": block(base / "live", True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = audit(args.base)
    if args.save:
        records.write(args.save, result)
    print("Verified", len(result["verified"]), "runs or study directories")
    print("Paired trials", result["replay"]["runs"] + result["live"]["runs"])
    print("Matched updates after restart", result["restart"]["matched_updates"])
