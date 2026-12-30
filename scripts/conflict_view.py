"""Build an offline comparison of verified conflict traces and feasibility witnesses."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import records
from scripts import conflicts

CHECKPOINTS = {"control": (512, 1200), "anchor": (1200, 2400)}
SEEDS = range(10, 16)


def cell(point):
    row, column = point
    return row * conflicts.TASK.size + column


def traces(cases, report):
    """Join by fixture ID, checking the recorded path against the original simulator."""
    rows = report["cases"]
    indexed = {r["id"]: r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != cases.keys():
        raise ValueError("duplicate, missing or unexpected conflict case ID")
    results = {}
    for key, case in cases.items():
        row = indexed[key]
        if conflicts.replay(case, row["actions"]) != row:
            raise ValueError(f"conflict replay mismatch for {key}")
        results[key] = {
            "path": [list(map(cell, frame)) for frame in row["positions"]],
            "moves": row["actions"],
            "arrivals": row["arrival_ticks"],
            "blocked": row["pair_blocked"],
            "waits": row["pair_waits"],
        }
    return results


def data(root):
    cases = {c.id: c for c in conflicts.fixtures()}
    maps = {
        key: {
            "family": c.family,
            "open": sorted(map(cell, c.free)),
            "goals": list(map(cell, c.goals)),
            "junction": cell(c.junction),
            "pocket": cell(c.pocket) if c.pocket is not None else None,
        }
        for key, c in cases.items()
    }
    runs = {}
    for seed in SEEDS:
        runs[seed] = {}
        for arm, steps in CHECKPOINTS.items():
            folder = root / "fork" / f"{arm}-{seed}"
            if not records.verify(folder)["source_matches"]:
                raise ValueError(f"source mismatch in {folder}")
            run = records.read(folder / "run.json")
            plan = run["plan"]
            if (
                (plan["seed"], plan["arm"], plan["start"]) != (seed, arm, 512)
                or run["scripts"]["conflicts.py"] != records.sha(Path(conflicts.__file__))
                or (folder / "failure.json").exists()
            ):
                raise ValueError(f"invalid run in {folder}")
            reports = records.read(folder / "conflicts.json")
            for step in steps:
                runs[seed][f"{arm}-{step}"] = traces(cases, reports[str(step)])
    return {
        "size": conflicts.TASK.size,
        "maps": maps,
        "runs": runs,
        "witness": traces(cases, conflicts.witnesses()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Evidence directory containing fork/")
    parser.add_argument("output", type=Path, help="Output HTML file")
    args = parser.parse_args()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(data(args.root), allow_nan=False, separators=(",", ":"))
    html = template.replace("/*TRACES*/", payload.replace("<", r"\u003c"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
