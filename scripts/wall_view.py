"""Build a self-contained comparison of proposed and executed wall actions."""

import argparse
import base64
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import records
from fleetbench.world import MOVES
from scripts import conflicts, wall_cases, wall_eval, wall_plot

CASES = tuple(c for c in wall_eval.CASES if c.family == "pocket" or c.family in wall_cases.FAMILIES)
CELLS = wall_plot.FITS + wall_plot.CONTROLS + (("credit", "wait"),)
DELTAS = MOVES.tolist()


def cell(xy):
    return 9 * xy[0] + xy[1]


def pack(case, row, execute):
    """Keep both commands and the observed destination, including on blocked moves."""
    trace, proposals, stats = row["trace"], row["proposals"], row["stats"]
    actions, path = trace["actions"], trace["positions"]
    if (
        row["id"] != case.id
        or row["family"] != case.family
        or path[0] != list(map(list, case.starts))
        or len(path) != len(actions) + 1
        or not 1 <= len(actions) <= 24
    ):
        raise ValueError(f"unexpected fixture or length for {case.id}")
    arrivals = [None] * 4
    frames = bytearray()
    for tick, (before, after, issued, proposed) in enumerate(
        zip(path[:-1], path[1:], actions, proposals, strict=True), 1
    ):
        for i, (src, dst, a, p) in enumerate(zip(before, after, issued, proposed, strict=True)):
            if any(type(k) is not int or not 0 <= k <= 4 for k in (a, p)):
                raise ValueError("invalid command")
            dr, dc = DELTAS[a]
            if tuple(dst) not in case.free or dst not in (src, [src[0] + dr, src[1] + dc]):
                raise ValueError("invalid destination")
            if arrivals[i] is None and tuple(dst) == case.goals[i]:
                arrivals[i] = tick
            frames.extend([cell(dst), 8 * p + a])
    if (
        len(frames) != 8 * len(actions)
        or max(t or 24 for t in arrivals) != len(actions)
        or trace != conflicts._outcome(case, path, actions, arrivals)
        or stats != wall_eval.score(case, trace, proposals, execute)
    ):
        raise ValueError(f"score or trace mismatch for {case.id}")
    return (
        base64.b64encode(frames).decode("ascii"),
        tuple(arrivals),
        stats["entry_tick"],
        stats["pass_tick"],
        stats["first_block"],
        stats["yield_clean"],
        stats["unaided"],
        stats["clean_native_hold"],
    )


def dataset(root):
    maps = [
        {
            "family": c.family,
            "orientation": c.id.split(c.family + "-")[1],
            "floor": sorted(map(cell, c.free)),
            "start": list(map(cell, c.starts)),
            "goals": list(map(cell, c.goals)),
            "bay": cell(c.pocket),
        }
        for c in CASES
    ]
    catalog, runs = {}, {}
    fingerprint = wall_cases.fingerprint()
    expected = {c.id for c in wall_eval.CASES}
    for seed in wall_plot.SEEDS:
        by_rule = runs[seed] = {}
        verified = set()
        for train, execute in CELLS:
            folder = root / "scores" / f"{train}-{seed}"
            if folder not in verified:
                receipt = records.read(folder / "run.json")
                if not records.verify(folder)["source_matches"] or (
                    receipt["train"],
                    receipt["seed"],
                    receipt["fresh"],
                ) != (train, seed, fingerprint):
                    raise ValueError(f"receipt mismatch in {folder}")
                verified.add(folder)
            source = folder / f"2912-{execute}.jsonl"
            with source.open(encoding="utf-8") as f:
                rows = list(map(json.loads, f))
            lookup = {r["id"]: r for r in rows}
            if len(rows) != len(lookup) or set(lookup) != expected:
                raise ValueError(f"unexpected or duplicate fixtures in {source}")
            indices = by_rule[f"{train}/{execute}"] = []
            for case in CASES:
                frame = pack(case, lookup[case.id], execute)
                indices.append(catalog.setdefault(frame, len(catalog)))
    return {"maps": maps, "catalog": list(catalog), "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Evidence directory containing scores/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("/*TRACES*/") != 1:
        raise ValueError("expected exactly one trace block")
    payload = json.dumps(dataset(args.root), separators=(",", ":"), allow_nan=False)
    page = template.replace("/*TRACES*/", payload.replace("<", r"\u003c"))
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(page)


if __name__ == "__main__":
    main()
