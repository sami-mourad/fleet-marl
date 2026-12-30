"""Build paired replays for QMIX, VDN and the exploratory state-value control."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import records
from scripts import mixing_cases, wall_cases, wall_eval
from scripts.wall_view import cell, pack

SEEDS = range(16, 22)
ARMS = ("qmix", "vdn", "offset")


def dataset(root):
    """Order by seed, then by the published fixture order within each suite."""
    suites = {"new": mixing_cases.fixtures(), "prior": wall_cases.fixtures()}
    boards, cases = [], []
    for suite, fixtures in suites.items():
        if len(fixtures) != 64:
            raise ValueError("expected eight layouts in eight orientations")
        for case in fixtures:
            cases.append(case)
            boards.append(
                {
                    "suite": suite,
                    "family": case.family,
                    "orientation": case.id.split(case.family + "-")[1],
                    "floor": sorted(map(cell, case.free)),
                    "start": list(map(cell, case.starts)),
                    "goals": list(map(cell, case.goals)),
                    "bay": cell(case.pocket),
                }
            )
    if len({(m["suite"], m["family"], m["orientation"]) for m in boards}) != len(boards):
        raise ValueError("ambiguous fixture")
    expected = {c.id for c in wall_eval.CASES} | {c.id for c in cases}
    fresh, prior = mixing_cases.fingerprint(), wall_cases.fingerprint()
    runs, catalog = {}, {}
    for seed in SEEDS:
        runs[seed] = {}
        for arm in ARMS:
            folder = root / "scores" / f"{arm}-{seed}"
            receipt = records.read(folder / "run.json")
            if not records.verify(folder)["source_matches"] or (
                receipt["arm"],
                receipt["seed"],
                receipt["fresh"],
                receipt["prior"],
            ) != (arm, seed, fresh, prior):
                raise ValueError(f"score receipt mismatch in {folder}")
            with (folder / "2912-mask.jsonl").open(encoding="utf-8") as stream:
                rows = list(map(json.loads, stream))
            by_id = {r["id"]: r for r in rows}
            if len(rows) != len(by_id) or set(by_id) != expected:
                raise ValueError(f"incomplete or repeated cases in {folder}")
            indices = runs[seed][arm] = []
            for case in cases:
                row = by_id[case.id]
                stats = row["stats"]
                record = (*pack(case, row, "mask"), stats["interventions"], stats["pair_blocks"])
                indices.append(catalog.setdefault(record, len(catalog)))
    return {"maps": boards, "catalog": list(catalog), "runs": runs}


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
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(template.replace("/*TRACES*/", payload.replace("<", r"\u003c")))


if __name__ == "__main__":
    main()
