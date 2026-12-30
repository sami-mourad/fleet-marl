"""Rebuild the collapse tables from run manifests, unaggregated outcomes and paired records."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.learner import state_digest
from scripts import ablate, finish_probe, stability

A = range(10, 13)
B = range(13, 16)
ALL = range(10, 16)
GROUPS = {
    "causes": {k: A for k in ablate.ARMS},
    "stability": {
        **{k: A for k in stability.SCRATCH},
        "continue": B,
        "immediate": ALL,
        "tenth_lr": ALL,
    },
    "tape": {"zero": A, "half": A},
    "discount": {"zero": A, "half": A},
    "centering": {"center": ALL},
    "multistep": {"multi": ALL},
}


def checked(folder):
    if not records.verify(folder)["source_matches"]:
        raise ValueError(f"source changed in {folder}")
    r = records.read(folder / "run.json")
    versions = r.get("scripts", {}).copy()
    if folder.name in ("routes", "finish"):
        versions.update(records.read(folder / "summary.json")["scripts"])
    if folder.name in ("paired", "paired-new"):
        versions.update({"finish_probe.py": r["script"], "qmix_probe.py": r["probe"]})
    if folder.name.startswith(("progress-", "base-")):
        versions["qmix_probe.py"] = r["script"]
    for name, digest in versions.items():
        if Path(name).name != name or records.sha(ROOT / "scripts" / name) != digest:
            raise ValueError(f"{name} changed since {folder.name}")
    return r


def events(file):
    with file.open() as f:
        return [json.loads(line) for line in f]


def scores(cases, group):
    initial = {"val": 1000, "fresh": 3000}[group]
    if [r["seed"] for r in cases] != list(range(initial, initial + 100)):
        raise ValueError("unpaired evaluation")
    if any(not 0 <= r["arrivals"] <= 4 or r["csr"] != int(r["arrivals"] == 4) for r in cases):
        raise ValueError("invalid team scores")
    return sum(r["csr"] for r in cases), sum(r["arrivals"] for r in cases)


def trajectory(folder, seed, arm):
    result = records.read(folder / "result.json")
    curve = result["curve"]
    if (result["seed"], result["name"]) != (seed, arm):
        raise ValueError("trial mismatch")
    found = set()
    rows = []
    for event in events(folder / "evaluations.jsonl"):
        step, group = event["step"], event["group"]
        teams, arrivals = scores(event["cases"], group)
        ref = curve[str(step)][group]
        if (teams, arrivals) != (
            ref.get("teams", ref.get("all")),
            ref.get("arrivals", ref.get("individuals")),
        ):
            raise ValueError(f"bad score in {folder}")
        if (step, group) in found:
            raise ValueError("duplicate evaluation")
        found.add((step, group))
        rows.append(
            {
                "study": folder.parent.name,
                "arm": arm,
                "seed": seed,
                "step": step,
                "split": group,
                "teams": teams,
                "arrivals": arrivals,
            }
        )
    if not all((s, g) in found for s in (512, 720, 1200) for g in ("val", "fresh")):
        raise ValueError(f"missing primary endpoint in {folder}")
    if (folder / "actor.pt").exists():
        weights = torch.load(folder / "actor.pt", weights_only=True, map_location="cpu")
        if state_digest(weights) != curve["1200"]["actor"]:
            raise ValueError("final actor mismatch")
    return rows


def matched(root, seed):
    reference = events(root / "causes" / f"control-{seed}" / "updates.jsonl")
    for arm in (
        "fixed_target",
        "fixed_off",
        "fixed_both",
        "static",
        "static_target",
        "static_off",
        "static_both",
        "retain",
        "behavior",
        "hold",
        "fast",
        "slow",
        "smooth",
        "off",
        "half",
        "bound",
    ):
        other = events(root / "causes" / f"{arm}-{seed}" / "updates.jsonl")
        for a, b in zip(reference, other, strict=True):
            if arm.startswith("fixed") and a["raw"] != b["raw"]:
                raise ValueError("tape input changed")
            if arm.startswith("static"):
                if b["ids"] != [i - (a["step"] - 512) for i in a["ids"]]:
                    raise ValueError("fixed draw mismatch")
            elif arm != "retain" and a["ids"] != b["ids"]:
                raise ValueError("replay draw mismatch")
    for arm in ("half", "zero"):
        other = events(root / "tape" / f"{arm}-{seed}" / "updates.jsonl")
        if any(
            a["consumed"] != b["consumed"] or a["ids"] != b["ids"]
            for a, b in zip(reference, other, strict=True)
        ):
            raise ValueError("counterfactual batch mismatch")
        consistent = events(root / "discount" / f"{arm}-{seed}" / "updates.jsonl")
        if any(
            a["raw"] != b["raw"] or a["ids"] != b["ids"]
            for a, b in zip(reference, consistent, strict=True)
        ):
            raise ValueError("discount experiment changed the replay inputs")
    end = root / f"m1plus/extension/progress-{seed}-1200"
    old = [e for e in events(end / "events.jsonl") if e["kind"] == "update"]
    for a, b in zip(reference, old, strict=True):
        if any(
            a[k] != b[k]
            for k in (
                "step",
                "ids",
                "consumed",
                "loss",
                "abs_td",
                "grad_norm",
                "sampled_ticks",
                "train_ticks",
            )
        ):
            raise ValueError("logged control mismatch")
    d = records.read(root / "causes" / f"control-{seed}" / "result.json")
    if d["digest"] != records.read(end / "training.json")["digest"]:
        raise ValueError("control state mismatch")


def mechanism(root):
    base = root / "mechanism"
    folders = [base / k for k in ("paired", "paired-new", "mixer", "finish", "routes")]
    for p in folders:
        checked(p)
    all_cases = events(folders[0] / "cases.jsonl") + events(folders[1] / "cases.jsonl")
    effects = records.read(folders[2] / "effects.json")
    output = {}
    for step in [512, 1200]:
        cases = [c for c in all_cases if c["step"] == step]
        data = finish_probe.summarize(cases)
        by_seed = []
        for s in ALL:
            selected = [c for c in cases if c["seed"] == s]
            keys = [(c["scenario"], c["agent"], c["goal"]) for c in selected]
            if keys != finish_probe.starts(finish_probe.Task(horizon=1), 256):
                raise ValueError("scenario pairing changed")
            parts = effects[f"{s}-{step}"]
            if not np.allclose(
                np.sum(list(parts.values()), axis=0),
                [c["bootstrap_gap"] for c in selected],
                atol=2e-6,
            ):
                raise ValueError("continuation breakdown mismatch")
            by_seed.append(
                {
                    "seed": s,
                    **finish_probe.summarize(selected),
                    **{k: mean(v) for k, v in parts.items()},
                }
            )
        output[str(step)] = {
            **data,
            **{k: mean(e[k] for e in by_seed) for k in ("gate", "peers", "state")},
            "by_seed": by_seed,
        }
    return output


def report(root):
    rows = []
    receipts = {}
    for s in ALL:
        src = root / ("m1plus/extension" if s in A else "replication/source")
        for step in (512, 1200):
            p = src / f"progress-{s}-{step}"
            checked(p)
            receipts[s, step] = records.read(p / "training.json")
    trials = 0
    for study, arms in GROUPS.items():
        for arm, seeds in arms.items():
            for s in seeds:
                folder = root / study / f"{arm}-{s}"
                r = checked(folder)
                curve = records.read(folder / "result.json")["curve"]
                rows.extend(trajectory(folder, s, arm))
                scratch = arm in stability.SCRATCH or study == "centering"
                steps = [e["step"] for e in events(folder / "updates.jsonl")]
                if steps != list(range(1 if scratch else 513, 1201)):
                    raise ValueError(f"incomplete optimizer history in {folder}")
                if not scratch and curve["512"]["actor"] != receipts[s, 512]["actor_sha256"]:
                    raise ValueError("forked actor changed")
                if not scratch and r["initial"] != receipts[s, 512]["digest"]:
                    raise ValueError("learner state at fork changed")
                if arm == "plain":
                    for step in (512, 1200):
                        baseline = root / f"m1plus/extension/base-{s}-{step}"
                        checked(baseline)
                        if (
                            curve[str(step)]["digest"]
                            != records.read(baseline / "training.json")["digest"]
                        ):
                            raise ValueError("plain fit mismatch")
                if study == "stability" and r["plan_sha256"] != records.sha(
                    ROOT / "docs/stability-plan.md"
                ):
                    raise ValueError("stability plan mismatch")
                if study == "centering" and r["plan_sha256"] != records.sha(
                    ROOT / "docs/centering-plan.md"
                ):
                    raise ValueError("centering plan mismatch")
                if study == "causes" and (
                    r["initial"] != receipts[s, 512]["digest"]
                    or r["plan_sha256"] != records.sha(ablate.PLAN)
                ):
                    raise ValueError("starting state changed")
                if (
                    arm in ("original", "continue")
                    and curve["1200"]["digest"] != receipts[s, 1200]["digest"]
                ):
                    raise ValueError("failed to reproduce full continuation")
                trials += 1
    for s in A:
        matched(root, s)
    totals = defaultdict(dict)
    for study, arms in GROUPS.items():
        for arm, seeds in arms.items():
            selection = [r for r in rows if r["study"] == study and r["arm"] == arm]
            for step, group in sorted({(v["step"], v["split"]) for v in selection}):
                items = [v for v in selection if v["step"] == step and v["split"] == group]
                if [v["seed"] for v in items] != list(seeds):
                    raise ValueError("unbalanced seed coverage")
                totals[f"{study}/{arm}"][f"{group}-{step}"] = {
                    "teams": sum(v["teams"] for v in items),
                    "teams_by_seed": [v["teams"] for v in items],
                    "arrivals": sum(v["arrivals"] for v in items),
                    "n": 100 * len(items),
                }
    return {
        "fits_or_continuations": trials,
        "paired": mechanism(root),
        "scores": dict(totals),
    }, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--build", type=Path)
    args = p.parse_args()
    result, rows = report(args.root)
    folder = args.build or ROOT / "results"
    if args.build:
        folder.mkdir(parents=True, exist_ok=False)
        records.write(folder / "ablation.json", result)
        with (folder / "ablation.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with (folder / "ablation.csv").open() as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError("outcome CSV mismatch")
        if result != records.read(folder / "ablation.json"):
            raise ValueError("summary mismatch")
    print(
        result["fits_or_continuations"], "training runs verified,", len(rows), "evaluation records"
    )


if __name__ == "__main__":
    main()
