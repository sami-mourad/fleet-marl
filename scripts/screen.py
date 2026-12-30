"""Verify the original learning screen and score the predeclared extension once."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench import online, records
from fleetbench.collector import collect_batch
from fleetbench.world import Task, validate
from scripts.deploy import load_actor
from scripts.diagnose_team import GoalSign

TASK = Task()
SCREEN = ("base", "fast", "slow", "scaled", "progress", "recipe", "wave1", "wave4")
EXTENSION = ("base", "progress", "geometry", "spatial")
REFERENCES = ("goal_sign", "random", "bfs")
SEEDS = {"val": 1000, "test": 5000}
PLAN = Path(__file__).resolve().parents[1] / "docs" / "extension-plan.md"


def checked_cases(cases, split):
    if [r["seed"] for r in cases] != list(range(SEEDS[split], SEEDS[split] + 100)):
        raise ValueError("expected 100 ordered scenario keys")
    for r in cases:
        if (
            not 0 <= r["arrivals"] <= 4
            or r["csr"] != int(r["arrivals"] == 4)
            or not 1 <= r["ticks"] <= 24
            or (not r["csr"] and r["ticks"] != 24)
            or not 0 <= r["blocked"] <= r["decisions"] <= 96
        ):
            raise ValueError("invalid episode outcome")
    return cases


def summary(cases):
    successes = [r["ticks"] for r in cases if r["csr"]]
    return {
        "n": len(cases),
        "teams": len(successes),
        "arrivals": sum(r["arrivals"] for r in cases),
        "any": sum(r["arrivals"] > 0 for r in cases),
        "mean_capped_cost": round(mean(r["decisions"] for r in cases), 4),
        "mean_success_makespan": round(mean(successes), 4) if successes else None,
        "blocked": sum(r["blocked"] for r in cases),
        "active": sum(r["decisions"] for r in cases),
    }


def paired(left, right):
    """Win/loss counts per paired scenario. Arrival wins compare the two team counts."""
    if len(left) != len(right) or any(a["seed"] != b["seed"] for a, b in zip(left, right)):
        raise ValueError("unpaired scenarios")

    def wins(field):
        deltas = [a[field] - b[field] for a, b in zip(left, right)]
        return [sum(x > 0 for x in deltas), sum(x == 0 for x in deltas), sum(x < 0 for x in deltas)]

    return {"teams": wins("csr"), "arrivals": wins("arrivals")}


def score(split, actor, version=0, *, random=False):
    keys = [(i, SEEDS[split] + i, version) for i in range(100)]
    rows, _ = collect_batch(TASK, actor, keys, float(random), split, teacher=actor is None)
    validate(TASK, rows, keys, split)
    return checked_cases(
        [{"seed": int(row["seed"]), **online._outcome(row)} for row in rows], split
    )


def read_fit(folder, name, seed, steps, batch, worlds):
    if not records.verify(folder)["source_matches"]:
        raise ValueError(f"training source mismatch for {folder.name}")
    data = records.read(folder / "training.json")
    plan = data["plan"]
    arm = "base" if name in ("wave1", "wave4") else name
    if (
        plan["task"] != asdict(TASK)
        or plan["arm"] != arm
        or plan["seed"] != seed
        or plan["batch"] != batch
        or plan["worlds"] != worlds
        or data["steps"] != steps
        or data["initial_step"] != (512 if steps == 1200 else 0)
        or data["heldout"] is not None
    ):
        raise ValueError(f"unexpected run configuration for {folder.name}")
    val = data["validation"]
    stats = summary(checked_cases(val["cases"], "val"))
    if stats["teams"] != val["all"] or stats["arrivals"] != val["individuals"]:
        raise ValueError("validation aggregate mismatch")
    return data


def updates(folder):
    with (folder / "events.jsonl").open() as stream:
        return [
            {k: v for k, v in r.items() if k != "update_ns"}
            for r in map(json.loads, stream)
            if r["kind"] == "update"
        ]


def preflight(root):
    screen, extension, actors = {}, {}, {}
    for arm in SCREEN:
        for seed in (7, 8, 9):
            key = f"{arm}-{seed}"
            steps = 469 if arm == "recipe" else (484 if arm.startswith("wave") else 485)
            r = read_fit(
                root / "learning" / key,
                arm,
                seed,
                steps,
                32 if arm == "recipe" else 8,
                4 if arm == "wave4" else 1,
            )
            if arm == "base":
                base = root / "diagnosis" / f"train-{seed}"
                records.verify(base)
                old = records.read(base / "training.json")
                if any(old[k] != r[k] for k in ("digest", "actor_sha256", "ticks", "steps")):
                    raise ValueError("original learner mismatch")
            screen[key] = r
    random = checked_cases(screen["base-7"]["random"]["cases"], "val")
    if any(r["random"]["cases"] != random for r in screen.values()):
        raise ValueError("inconsistent random reference")
    for steps, arms in [(512, EXTENSION), (1200, EXTENSION[:2])]:
        for arm in arms:
            for seed in (10, 11, 12):
                key = f"{arm}-{seed}-{steps}"
                folder = root / "extension" / key
                extension[key] = read_fit(folder, arm, seed, steps, 16, 4)
                actors[key] = load_actor(folder)
    full = root / "continuity"
    records.verify(full)
    full_result = records.read(full / "training.json")
    resumed = extension["progress-10-1200"]
    prefix = updates(root / "extension/progress-10-512")
    tail = updates(root / "extension/progress-10-1200")
    if (
        len(prefix) != 512
        or len(tail) != 688
        or prefix + tail != updates(full)
        or any(
            full_result[k] != resumed[k]
            for k in ("plan", "digest", "actor_sha256", "ticks", "validation")
        )
    ):
        raise ValueError("continuation does not match uninterrupted training")
    return screen, extension, actors, random


def joined(items):
    return [case for group in items for case in group]


def aggregate(groups, refs, split):
    result = {}
    for label, cases in groups.items():
        merged = joined(cases)
        result[label] = {
            **summary(merged),
            "teams_by_seed": [summary(c)["teams"] for c in cases],
            "arrivals_by_seed": [summary(c)["arrivals"] for c in cases],
            "paired": {k: paired(merged, v * len(cases)) for k, v in refs[split].items()},
        }
    return result


def describe(fits, refs, secondary=None):
    budgets, by_split = {}, {"val": {}}
    if secondary is not None:
        by_split["test"] = {}
    for key, r in fits.items():
        label = key.split("-")[0]
        if secondary is not None:
            label += f"-{r['steps']}"
        prev = fits[key.removesuffix("-1200") + "-512"] if r["initial_step"] else {}
        budgets[key] = {
            "steps": r["steps"],
            "ticks": r["ticks"],
            "batch": r["plan"]["batch"],
            "worlds": r["plan"]["worlds"],
            "sampled_ticks": r["sampled_ticks"] + prev.get("sampled_ticks", 0),
            "train_s": round(r["train_s"] + prev.get("train_s", 0), 4),
        }
        if "fresh" in r:
            for group in ("seen", "fresh"):
                g = r[group]
                budgets[key][group] = {"n": g["n"], "teams": g["all"], "arrivals": g["individuals"]}
        by_split["val"].setdefault(label, []).append(r["validation"]["cases"])
        if secondary is not None:
            by_split["test"].setdefault(label, []).append(secondary[key])
    output = {"training": budgets}
    for split, groups in by_split.items():
        output[split] = aggregate(groups, refs, split)
        contrasts = (
            [
                ("progress-512", "base-512"),
                ("geometry-512", "progress-512"),
                ("spatial-512", "geometry-512"),
                ("spatial-512", "progress-512"),
                ("base-1200", "base-512"),
                ("progress-1200", "progress-512"),
                ("progress-1200", "base-1200"),
            ]
            if secondary is not None
            else [(a, "base") for a in SCREEN[1:6]] + [("wave4", "wave1")]
        )
        output[split + "_paired"] = {
            f"{a}/{b}": paired(joined(groups[a]), joined(groups[b])) for a, b in contrasts
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, help="New secondary receipt directory")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    screen, extension, actors, random = preflight(args.root)
    with records.recording(args.out, TASK):
        plan = {
            "plan_sha256": records.sha(PLAN),
            "screen_sha256": records.sha(Path(__file__)),
            "seeds": SEEDS,
            "actors": {k: v["actor_sha256"] for k, v in extension.items()},
        }
        records.write(args.out / "plan.json", plan)
        refs = {}
        for split in SEEDS:
            refs[split] = {
                "goal_sign": score(split, GoalSign()),
                "random": random if split == "val" else score(split, GoalSign(), random=True),
                "bfs": score(split, None),
            }
        records.write(args.out / "references.json", refs)
        secondary = {}
        for key, actor in actors.items():
            cases = score("test", actor, extension[key]["steps"])
            secondary[key] = cases
            records.write(
                args.out / f"{key}.json",
                {
                    "actor_sha256": extension[key]["actor_sha256"],
                    "cases": cases,
                    "scores": summary(cases),
                    "paired": {k: paired(cases, v) for k, v in refs["test"].items()},
                },
            )
    result = {
        "plan_sha256": records.sha(PLAN),
        "secondary_files": records.read(args.out / "manifest.json")["files"],
        "paired_order": ["first wins", "tie", "second wins"],
        "val_scenarios": [1000, 1099],
        "test_scenarios": [5000, 5099],
        "screen_training_seeds": [7, 8, 9],
        "extension_training_seeds": [10, 11, 12],
        "base_digests": {k: r["digest"] for k, r in screen.items() if k.startswith("base-")},
        "continuity": {
            "key": "progress-10-1200",
            "exact_updates": 1200,
            "digest": extension["progress-10-1200"]["digest"],
        },
        "references": {split: {k: summary(c) for k, c in v.items()} for split, v in refs.items()},
        "screen": describe(screen, refs),
        "extension": describe(extension, refs, secondary),
    }
    records.write(args.report, result)


if __name__ == "__main__":
    main()
