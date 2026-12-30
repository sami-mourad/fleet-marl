"""Reconstruct the six masked QMIX reference records from their fixed CPU evidence ZIP."""

import argparse
import csv
import hashlib
import io
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.collector import actor_hash
from fleetbench.learner import START, WIDTH
from fleetbench.world import MOVES
from scripts import (
    ablate,
    bay_eval,
    bay_policy,
    wall_cases,
    wall_eval,
    wall_policy,
    wall_report,
    wall_train,
)

# The mixer fit records still fingerprint the original masked-baseline.json.
LOCK = ROOT / "results/masked-baseline-rc3.json"
TABLE = ROOT / "results/wall.csv"
ARCHIVE = "fleet-marl-wall-evidence.zip"
SHA256 = "f7aa6e170a2c793cabde6a449a603b11f700279545a926cb5dfce5eff332b94b"
SEEDS = tuple(range(16, 22))
STEP = 2912
RULE = "mask"
METRICS = ("n", "team", "team_clean", "yield_clean", "clean_native_hold", "unaided")


def contract():
    plan = wall_train.config(RULE, SEEDS[0])
    del plan["seed"]
    return {
        "training": plan,
        "evaluation": {
            "rule": RULE,
            "epsilon": 0,
            "actor": "shared GRU",
            "hidden_width": WIDTH,
            "features": wall_policy.T.features,
            "hidden_reset": "zero at episode start",
            "previous_action": "executed index",
            "initial_action_token": START,
            "order": ["stay", "up", "down", "left", "right"],
            "delta_row_col": MOVES.tolist(),
            "wall_features_by_action": [None, *wall_policy.INDEX.tolist()[1:]],
            "stay_always_legal": True,
            "mask_peers": False,
            "retired_action": 0,
            "selection": "argmax over legal actions with lowest index breaking ties",
            "collision_system": "block_both",
            "on_target": "finish",
            "validation_seeds_inclusive": [1000, 1099],
            "fresh_sha256": wall_cases.fingerprint(),
        },
        "selector_sha256": records.sha(Path(wall_policy.__file__)),
        "training_plan_sha256": records.sha(wall_train.PLAN),
        "results_sha256": records.sha(TABLE),
        "requirements_sha256": records.sha(ROOT / "requirements-linux-cpu.lock"),
    }


def published():
    """Require exactly one row per seed and evaluation group in the standard treatment."""
    result = {}
    with TABLE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["train"] == row["execute"] == RULE:
                key = int(row["seed"]), row["group"]
                if key in result:
                    raise ValueError(f"duplicate masked result {key}")
                result[key] = {k: int(row[k]) for k in METRICS if row[k]}
    if set(result) != {(s, g) for s in SEEDS for g in wall_report.GROUPS}:
        raise ValueError("missing or extra masked result")
    return result


def replay(root, seed, expected):
    name = f"mask-{seed}"
    fit = root / "fits" / name
    scores = root / "scores" / name
    initial = bay_policy.learner("plain", seed).digest()
    wall_report.check_train(fit, RULE, seed, wall_report.expected(seed), initial)
    if not records.verify(scores)["source_matches"] or records.read(
        scores / "run.json"
    ) != wall_eval.receipt(fit, RULE, seed):
        raise ValueError(f"masked evaluation receipts changed for {seed}")
    actor = bay_eval.load(fit, STEP)
    conflict = scores / f"{STEP}-{RULE}.jsonl"
    validation = scores / f"{STEP}-{RULE}-val.json"
    traces = wall_eval.trials(actor, RULE)
    val = wall_eval.validation(actor, RULE, STEP)
    if traces != wall_report.rows(conflict) or val != records.read(validation):
        raise ValueError(f"masked replay changed for {seed}")
    groups = wall_report.by_group(traces, val)
    counts = {}
    for group in wall_report.GROUPS:
        totals = wall_report.counts(groups[group])
        counts[group] = {k: totals[k] for k in METRICS if k in totals}
        if counts[group] != expected[seed, group]:
            raise ValueError(f"published result changed for {seed} {group}")
    weights = fit / f"actor-{STEP}.pt"
    return {
        "seed": seed,
        "weights": weights.relative_to(root.parent).as_posix(),
        "weights_sha256": records.sha(weights),
        "tensor_sha256": actor_hash(actor),
        "fit_manifest_sha256": records.sha(fit / "manifest.json"),
        "conflicts_sha256": records.sha(conflict),
        "validation_sha256": records.sha(validation),
        "results": counts,
    }


def freeze(archive):
    # Check exactly the bytes we consume before opening the ZIP or loading any tensors.
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected wall evidence ZIP digest")
    expected = published()
    with tempfile.TemporaryDirectory() as tmp, ZipFile(io.BytesIO(data)) as z:
        prefixes = tuple(f"wall-evidence/{d}/mask-{s}/" for d in ("fits", "scores") for s in SEEDS)
        z.extractall(tmp, [n for n in z.namelist() if n.startswith(prefixes)])
        actors = [replay(Path(tmp) / "wall-evidence", s, expected) for s in SEEDS]
    return {
        "schema": 1,
        "baseline": "pogema-qmix-mask-v1",
        "archive": {"name": ARCHIVE, "sha256": SHA256},
        "step": STEP,
        "contract": contract(),
        "actors": actors,
        "totals": {
            group: {
                metric: sum(a["results"][group][metric] for a in actors)
                for metric in actors[0]["results"][group]
            }
            for group in wall_report.GROUPS
        },
    }


def verify(archive, output=None):
    result = freeze(archive)
    if output is None:
        if result != records.read(LOCK):
            raise ValueError("masked QMIX baseline differs from the frozen release")
    else:
        records.write(output, result)
    fresh = result["totals"]["fresh"]
    print(
        f"Verified {len(SEEDS)} masked actors at {STEP} updates. "
        f"Fresh clean yields {fresh['yield_clean']}/{fresh['n']}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--build", type=Path, help="write a new record instead of comparing")
    args = parser.parse_args()
    ablate.init()
    verify(args.archive, args.build)
