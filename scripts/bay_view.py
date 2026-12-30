"""Build the offline passing-bay viewer from the three endpoint score directories."""

import argparse
import base64
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import records
from scripts import bay_cases, bay_eval, bay_rule, conflicts

STAGES = {"shelves": 2400, "practice": 2912, "longer": 2912}
POLICIES = ("plain", "attention", "radio", "both")
CASES = tuple(c for c in bay_eval.CASES if c.pocket is not None)


def cell(xy):
    return xy[0] * 9 + xy[1]


def pack(case, trace, received, bits, stats):
    """Two bytes per agent per tick. Preserve the recorded cell even on a blocked move."""
    moves, path = trace["actions"], trace["positions"]
    if (
        trace["id"] != case.id
        or path[0] != list(map(list, case.starts))
        or len(path) != len(moves) + 1
        or bay_eval.score(case, trace) != stats
    ):
        raise ValueError(f"trace mismatch for {case.id}")
    frames = bytearray()
    signals = received if received else [[0] * 4] * len(moves)
    for points, actions, flags in zip(path[1:], moves, signals, strict=True):
        for xy, action, flag in zip(points, actions, flags, strict=True):
            if tuple(xy) not in case.free or action not in range(5) or flag not in (0, 1):
                raise ValueError("invalid recorded frame")
            frames.extend((cell(xy), action + 8 * flag))
    return (
        base64.b64encode(frames).decode("ascii"),
        tuple(trace["arrival_ticks"]),
        stats["entry_tick"],
        stats["pass_tick"],
        stats["first_block"],
        stats["early"],
        stats["pass_before_block"],
        stats["wall_blocks"],
        stats["pair_blocks"],
        trace["pair_waits"],
        bits,
    )


def load(folder, mode, step, radio, intern):
    with (folder / f"{step}-{mode}.jsonl").open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {c.id for c in bay_eval.CASES}:
        raise ValueError(f"missing, unexpected or duplicate fixture in {folder}")
    indices = []
    for c in CASES:
        r = by_id[c.id]
        if r["family"] != c.family or bool(r["received"]) != radio or bool(r["bits"]) != radio:
            raise ValueError(f"wrong family or radio mode in {folder}")
        indices.append(intern(pack(c, r["trace"], r["received"], r["bits"], r["stats"])))
    return indices


def dataset(root):
    runs, catalog = {}, {}
    fingerprint = bay_cases.fingerprint()
    evaluator = records.sha(Path(bay_eval.__file__))

    def intern(item):
        return catalog.setdefault(item, len(catalog))

    for seed in bay_eval.bay_train.SEEDS:
        run = runs[seed] = {}
        for stage, step in STAGES.items():
            for policy in POLICIES:
                folder = root / "scores" / stage / f"{policy}-{seed}"
                if not records.verify(folder)["source_matches"]:
                    raise ValueError(f"source mismatch in {folder}")
                info = records.read(folder / "run.json")
                plan = info["plan"]
                radio = policy in ("radio", "both")
                if (
                    info["fixtures"] != fingerprint
                    or info["scripts"]["bay_eval.py"] != evaluator
                    or plan.get("branch", "shelves") != stage
                    or (plan["seed"], plan["policy"], plan["updates"], plan["heading"])
                    != (seed, policy, step, radio)
                ):
                    raise ValueError(f"unexpected evaluation receipt in {folder}")
                key = f"{stage}/{policy}"
                run[key] = load(folder, "on", step, radio, intern)
                if radio:
                    run[key + "-muted"] = load(folder, "muted", step, False, intern)
    maps, witness, rule = [], [], []
    local = bay_rule.Rule()
    for case in CASES:
        maps.append(
            {
                "family": case.family,
                "orientation": case.id.split(case.family + "-")[1],
                "open": sorted(map(cell, case.free)),
                "starts": list(map(cell, case.starts)),
                "goals": list(map(cell, case.goals)),
                "junction": cell(case.junction),
                "pocket": cell(case.pocket),
            }
        )
        for dest, trace in (
            (witness, conflicts.replay(case, case.witness)),
            (rule, conflicts._rollout(case, actor=local)),
        ):
            dest.append(intern(pack(case, trace, [], 0, bay_eval.score(case, trace))))
    return {"maps": maps, "catalog": list(catalog), "runs": runs, "witness": witness, "rule": rule}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Evidence root containing scores/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    payload = json.dumps(dataset(args.root), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        template.replace("/*TRACES*/", payload.replace("<", r"\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    main()
