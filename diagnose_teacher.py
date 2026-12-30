"""Separate goal failure, stationary suffixes and observation aliasing. Uses validation only."""

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "snapshot"))
from fleetbench.world import Task, collect, validate


def assess(stage):
    t = Task(stage=stage)
    counts = collections.defaultdict(collections.Counter)
    cases = []
    for i in range(20):
        spec = (i, 1000 + i, 0)
        row, _ = collect(t, None, spec, "scripted", 0.0, "val", teacher=True)
        validate(t, np.array([row]), [spec])
        n = int(row["valid"].sum())
        suffix = 0
        for j in range(n - 1, -1, -1):
            if not np.array_equal(row["state"][j], row["state"][j + 1]):
                break
            suffix += 1
        for j in range(n):
            for a in np.flatnonzero(row["alive"][j]):
                counts[row["obs"][j, a].tobytes()][int(row["action"][j, a])] += 1
        cases.append(
            {"seed": spec[1], "success": bool(row["terminal"].any()), "stationary_tail": suffix}
        )
    total = sum(sum(c.values()) for c in counts.values())
    misses = sum(sum(c.values()) - max(c.values()) for c in counts.values())
    return {
        "stage": stage,
        "failures": sum(not x["success"] for x in cases),
        "failed_static_last_4": sum(not x["success"] and x["stationary_tail"] >= 4 for x in cases),
        "active_labels": total,
        "distinct_observations": len(counts),
        "conflicting_observations": sum(len(c) > 1 for c in counts.values()),
        "minimum_exact_frame_errors": misses,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps([assess(i) for i in range(3)], indent=2))
