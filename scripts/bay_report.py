"""Verify matched training schedules and rebuild all passing-bay comparisons."""

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from scripts import bay_cases, bay_eval, bay_practice, bay_rule, bay_train
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts.retire_report import require, rows

GROUPS = ("shelves", *bay_practice.BRANCHES)
SEEDS = bay_train.SEEDS


def verify_updates(events, base, plan):
    start = plan["start"]
    require(len(events) == len(base) == plan["updates"] - start, "training budget")
    ticks = bits = 0
    for i, (event, ref) in enumerate(zip(events, base, strict=True), start + 1):
        ids = event["ids"]
        require(
            event["step"] == i
            and len(set(ids)) == len(ids) == 16
            and min(ids) >= max(0, i + 15 - 256)
            and max(ids) < i + 15
            and ids == ref["ids"]
            and event["scenario"] == ref["scenario"],
            i,
        )
        require(
            event["train_ticks"] > ticks
            and event["bits"] >= bits
            and (plan["heading"] or event["bits"] == 0),
            i,
        )
        require(
            all(math.isfinite(event[k]) and event[k] >= 0 for k in ("grad_norm", "abs_td", "loss"))
            and 0.05 <= event["epsilon"] <= 1,
            i,
        )
        if start:
            custom = plan["branch"] == "practice" and (i - 1) % 4 >= 2
            expected = bay_practice.template(event["scenario"]).id if custom else None
            require(event["case"] == expected and event["epsilon"] == 0.05, i)
        ticks, bits = event["train_ticks"], event["bits"]
    return ticks, bits


def verify_fit(folder, group, arm, seed, base, archive, replay):
    require(records.verify(folder)["source_matches"], folder)
    run = records.read(folder / "run.json")
    info = records.read(folder / "training.json")
    plan = bay_train.config(arm, seed)
    if group == "shelves":
        code = bay_train.hashes()
        design = bay_train.PLAN
        snaps = bay_train.CHECKS
    else:
        code = bay_practice.hashes()
        design = ROOT / "docs/bay-practice-plan.md"
        snaps = (bay_practice.END,)
        plan.update(branch=group, start=2400, updates=bay_practice.END)
        parent = folder.parents[1] / "shelves" / folder.name
        old = records.read(parent / "training.json")["snapshots"]["2400"]
        require(
            run["initial"] == old["digest"]
            and run["parent"] == records.sha(parent / "manifest.json")
            and info["practice_episodes"] == (256 if group == "practice" else 0),
            folder,
        )
    require(
        run["scripts"] == code
        and run["plan_sha256"] == records.sha(design)
        and run["plan"] == info["plan"] == plan
        and sorted(map(int, info["snapshots"])) == sorted(snaps),
        folder,
    )
    events = rows(folder / "updates.jsonl")
    counts = verify_updates(events, base, plan)
    last = info["snapshots"][str(plan["updates"])]
    require(counts == (last["ticks"], last["bits"]), folder)
    if group == "shelves":
        if arm == "plain":
            require(last["actor"] == archive[str(seed)]["actor"], folder)
            if replay:
                model = bp.learner(arm, seed)
                pool = p.Replay(bp.TASK, seed, 15, 4)
                p.restore(folder / "checkpoint.pt", plan, model, pool)
                require(model.digest() == last["digest"], folder)
        require(
            records.sha(folder / "checkpoint.pt")
            == records.read(folder / "checkpoint.json")["sha256"],
            folder,
        )
    return plan


def verify_score(path, folder, step, mode, entry, radio, replay):
    label = f"{step}-{mode}"
    trace = rows(path / f"{label}.jsonl")
    require(len(trace) == len(bay_eval.CASES), path)
    for item, case in zip(trace, bay_eval.CASES, strict=True):
        require(
            item["id"] == case.id == item["trace"]["id"]
            and item["family"] == case.family
            and item["stats"] == bay_eval.score(case, item["trace"]),
            path,
        )
        require(
            (radio and len(item["received"]) == len(item["trace"]["actions"]))
            or (not radio and not item["bits"] and not item["received"]),
            path,
        )
    require(bay_eval.summary(trace) == entry["families"], path)
    if entry["val"]:
        cases = records.read(path / f"{label}-val.json")
        val = entry["val"]
        require(
            [c["seed"] for c in cases] == list(range(1000, 1100))
            and val["teams"] == sum(c["csr"] for c in cases)
            and all(val[k] == sum(c[k] for c in cases) for k in ("arrivals", "ticks")),
            path,
        )
    if replay:
        actor = bay_eval.load(folder, step)
        require(bay_eval.trials(actor, radio) == trace, path)
        if entry["val"]:
            require(bay_eval.validation(actor, radio, step) == {**val, "cases": cases}, path)
    return trace


def verify_scores(root, group, arm, seed, plan, replay):
    path = root / "scores" / group / f"{arm}-{seed}"
    folder = root / group / path.name
    require(records.verify(path)["source_matches"], path)
    run = records.read(path / "run.json")
    require(
        run["plan"] == plan
        and run["scripts"]["bay_eval.py"] == records.sha(Path(bay_eval.__file__))
        and run["training_manifest"] == records.sha(folder / "manifest.json")
        and run["fixtures"] == bay_cases.fingerprint(),
        path,
    )
    entries = records.read(path / "result.json")
    checks = bay_train.CHECKS if group == "shelves" else (bay_practice.END,)
    keys = [(s, "on") for s in checks]
    if plan["heading"]:
        keys.append((plan["updates"], "muted"))
    require([(e["step"], e["mode"]) for e in entries] == keys, path)
    comparisons = {}
    data = []
    for entry in entries:
        step, mode = entry["step"], entry["mode"]
        radio = plan["heading"] and mode == "on"
        require(bool(entry["val"]) == (step == plan["updates"]), path)
        traces = verify_score(path, folder, step, mode, entry, radio, replay)
        if step == plan["updates"]:
            comparisons[mode] = traces
        for family in bay_eval.FAMILIES:
            data.append(
                {
                    "group": group,
                    "arm": arm,
                    "seed": seed,
                    "mode": mode,
                    "step": step,
                    "family": family,
                    **entry["families"][family],
                    **{"val_" + k: v for k, v in (entry["val"] or {}).items()},
                }
            )
    return data, comparisons


def contrast(group, name, seed, first, second):
    """Within the same seed and fixture count gains and losses, not just net change."""
    result = []
    for family in ("pocket", "transfer"):
        pairs = [
            (a["stats"], b["stats"])
            for a, b in zip(first, second, strict=True)
            if a["family"] == "pocket"
            and family == "pocket"
            or a["family"] in bay_cases.FAMILIES
            and family == "transfer"
        ]
        for outcome in ("team", "early", "early_team", "early_pass_team", "clean"):
            gains = sum(b[outcome] > a[outcome] for a, b in pairs)
            losses = sum(a[outcome] > b[outcome] for a, b in pairs)
            result.append(
                {
                    "group": group,
                    "change": name,
                    "seed": seed,
                    "family": family,
                    "outcome": outcome,
                    "n": len(pairs),
                    "gains": gains,
                    "losses": losses,
                    "delta": gains - losses,
                }
            )
    return result


def audit(root, replay=False):
    for d in ("prefix", "exposure"):
        require(records.verify(root / d)["source_matches"], d)
    require(
        (root / "exposure/bay-exposure.json").read_bytes()
        == (ROOT / "results/bay-exposure.json").read_bytes(),
        "replay exposure",
    )
    archive = records.read(root / "prefix/run.json")["inputs"]
    data = []
    effects = []
    for seed in SEEDS:
        prior = {}
        for group in GROUPS:
            arms = tuple(bp.ARMS) if group == "shelves" else bay_practice.ARMS
            ref = rows(root / group / f"plain-{seed}" / "updates.jsonl")
            if group == "practice":
                verify_updates(
                    ref,
                    rows(root / "longer" / f"plain-{seed}" / "updates.jsonl"),
                    records.read(root / group / f"plain-{seed}" / "training.json")["plan"],
                )
            policies = {}
            for arm in arms:
                plan = verify_fit(
                    root / group / f"{arm}-{seed}", group, arm, seed, ref, archive, replay
                )
                metrics, runs = verify_scores(root, group, arm, seed, plan, replay)
                data += metrics
                policies[arm] = runs["on"]
                if "muted" in runs:
                    effects += contrast(group, f"unmute-{arm}", seed, runs["muted"], runs["on"])
                if group == "practice":
                    effects += contrast(group, f"practice-{arm}", seed, prior[arm], runs["on"])
            for left, right in [
                ("plain", "attention"),
                ("plain", "radio"),
                ("attention", "both"),
                ("radio", "both"),
                ("pool", "attention"),
                ("pool_radio", "both"),
            ]:
                if left in policies:
                    effects += contrast(
                        group, f"{left}-to-{right}", seed, policies[left], policies[right]
                    )
            if group == "longer":
                prior = policies
        print("checked training and evaluations for", seed, flush=True)
    return data, effects


def compare_archive(root, archive):
    """All historical control events, selected weights and actions stay paired."""
    for seed in SEEDS:
        new = root / "shelves" / f"plain-{seed}"
        old = archive / "scratch" / f"anchor-{seed}"
        require(records.verify(old)["source_matches"], old)
        a = records.read(new / "training.json")["snapshots"]
        b = records.read(old / "training.json")["curve"]
        for step in bay_train.CHECKS:
            require(
                all(a[str(step)][k] == b[str(step)][k] for k in ("actor", "digest", "ticks")), new
            )
        for x, y in zip(rows(new / "updates.jsonl"), rows(old / "updates.jsonl"), strict=True):
            require(x.pop("bits") == 0 and x == y, new)
        historical = records.read(old / "conflicts.json")["2400"]["cases"]
        check = rows(root / "scores" / "shelves" / new.name / "2400-on.jsonl")
        require([e["trace"] for e in check[:16]] == historical, new)
    print("Matched 14,400 control updates to the previous retirement archive")


def write_csv(data):
    out = io.StringIO()
    columns = list(dict.fromkeys(k for d in data for k in d))
    writer = csv.DictWriter(out, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return out.getvalue()


def render(root, build, replay):
    data, effects = audit(root, replay)
    products = {"bay.csv": write_csv(data), "bay-paired.csv": write_csv(effects)}
    scripted = bay_eval.trials(bay_rule.Rule(), False)
    products["bay-rule.json"] = (
        json.dumps(bay_eval.summary(scripted), sort_keys=True, indent=2) + "\n"
    )
    if build:
        build.mkdir(parents=True, exist_ok=False)
    for name, text in products.items():
        if build:
            (build / name).write_text(text)
        else:
            require((ROOT / "results" / name).read_text() == text, name)
    print(len(data), "family rows,", len(effects), "paired rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--archive", type=Path, help="compare baseline to retirement-evidence")
    args = parser.parse_args()
    bay_train.ablate.init()
    if args.archive:
        compare_archive(args.root, args.archive)
    render(args.root, args.build, args.replay)
