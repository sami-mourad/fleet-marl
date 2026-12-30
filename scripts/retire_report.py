"""Verify the complete local retirement study and rebuild its per-seed CSV."""

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from scripts import conflicts
from scripts import finish_probe as fp
from scripts import qmix_probe as p
from scripts import retire_study as study
from scripts.retirement import ARMS, install

PRIMARY = ("control", "anchor")
COHORTS = {"fork": range(10, 16), "scratch": range(16, 22), "tape": range(10, 13)}


def rows(path):
    with path.open() as f:
        return list(map(json.loads, f))


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid retirement evidence at {label}")


def compare_updates(events, reference, start, end, tape):
    require([e["step"] for e in events] == list(range(start + 1, end + 1)), "update order")
    require(len(reference) >= len(events), "reference length")
    ticks = 0
    for event, other in zip(events, reference[: len(events)], strict=True):
        step = event["step"]
        ids = event["ids"]
        require(
            len(set(ids)) == len(ids) == 16
            and min(ids) >= max(0, step + 15 - 256)
            and max(ids) < step + 15
            and event["train_ticks"] > ticks,
            step,
        )
        ticks = event["train_ticks"]
        for key in ("step", "ids", "scenario") + (
            ("consumed", "raw", "train_ticks") if tape else ()
        ):
            require(event[key] == other[key], f"{key} at step {step}")
        require(
            all(math.isfinite(event[k]) and event[k] >= 0 for k in ("grad_norm", "loss", "abs_td")),
            step,
        )


def score(cases, group):
    begin = {"val": 1000, "fresh": 3000}[group]
    require([c["seed"] for c in cases] == list(range(begin, begin + 100)), group)
    require(
        all(
            0 <= c["arrivals"] <= 4
            and (c["arrivals"] == 4) == bool(c["csr"])
            and 1 <= c["ticks"] <= 24
            and c["timeout"] == (c["ticks"] == 24)
            and 0 <= c["blocked"] <= c["decisions"] <= 96
            for c in cases
        ),
        group,
    )
    n = len(cases)
    teams = sum(c["csr"] for c in cases)
    individuals = sum(c["arrivals"] for c in cases)
    live = sum(c["decisions"] for c in cases)
    return {
        "n": n,
        "all": teams,
        "individuals": individuals,
        "csr": teams / n,
        "isr": individuals / (4 * n),
        "any": sum(c["arrivals"] > 0 for c in cases),
        "capped_cost": live / n,
        "mean_length": sum(c["ticks"] for c in cases) / n,
        "bits_per_tick": 0.0,
        "blocked_per_decision": sum(c["blocked"] for c in cases) / live,
    }


def family_metrics(trace):
    out = {}
    for f in conflicts.FAMILIES:
        cases = [c for c in trace["cases"] if c["family"] == f]
        successes = [c for c in cases if c["team_success"]]
        if f == "pocket":
            require(all(c["pocket_used"] and c["pair_detour"] for c in successes), f)
        else:
            require(
                all(abs(a - b) >= 2 for a, b in (c["pair_junction_ticks"] for c in successes)), f
            )
        out.update(
            {
                f + "_teams": len(successes),
                f + "_pairs": sum(c["pair_success"] for c in cases),
                f + "_success_no_pair_blocks": sum(not c["pair_blocked"] for c in successes),
                f + "_success_any_pair_wait": sum(bool(c["pair_waits"]) for c in successes),
                f + "_success_detour": sum(c["pair_detour"] for c in successes),
            }
        )
    return out


def actor_at(folder, step, expected):
    actor = p.Actor(p.Task()).eval()
    actor.load_state_dict(
        torch.load(folder / f"actor-{step}.pt", weights_only=True, map_location="cpu")
    )
    require(p.actor_hash(actor) == expected, folder)
    return actor


def check_run(path, mode, arm, seed, reference, original, replay):
    require(records.verify(path)["source_matches"], path)
    run, result = records.read(path / "run.json"), records.read(path / "training.json")
    plan = result["plan"]
    end = 2400 if mode != "tape" and arm in PRIMARY else 1200
    start = 0 if mode == "scratch" else 512
    scripts = study.sources()
    expected = study.settings(arm, seed, start)
    if mode == "tape":
        scripts["retire_tape.py"] = records.sha(ROOT / "scripts/retire_tape.py")
        expected["recorded"] = plan["recorded"]
    require(
        plan == run["plan"] == expected
        and run["scripts"] == scripts
        and run["plan_sha256"] == records.sha(study.PLAN)
        and result["heldout"] is None
        and run["original"] == original
        and end == run["stop"] == result["steps"],
        path,
    )
    events = rows(path / "updates.jsonl")
    compare_updates(events, reference, start, end, mode == "tape")
    curve = result["curve"]
    steps = [s for s in study.CHECKS if s <= end]
    special = [s for s in steps if s in (512, 1200, 2400)]
    require(
        sorted(map(int, curve)) == steps
        and result["ticks"] == events[-1]["train_ticks"]
        and result["actor_sha256"] == curve[str(end)]["actor"]
        and result["digest"] == curve[str(end)]["digest"],
        path,
    )
    evaluations = rows(path / "evaluations.jsonl")
    keys = [(s, g) for s in steps for g in (("val", "fresh") if s in special else ("val",))]
    require([(e["step"], e["group"]) for e in evaluations] == keys, path)
    for e in evaluations:
        require(score(e["cases"], e["group"]) == curve[str(e["step"])][e["group"]], path)
    pairs = rows(path / "paired.jsonl")
    require([e["step"] for e in pairs] == steps, path)
    subjects = fp.starts(p.Task(horizon=1), 256)
    traces = records.read(path / "conflicts.json")
    require(sorted(map(int, traces)) == special, path)
    receipt = records.read(path / "checkpoint.json")
    require(
        receipt["sha256"] == records.sha(path / "checkpoint.pt")
        and receipt["steps"] == end
        and receipt["ticks"] == result["ticks"],
        path,
    )
    if replay:
        model = p.make_learner(p.Task(), seed, "cpu", "progress")
        install(model, arm)
        pool = p.Replay(p.Task(), seed, 15, 4)
        p.restore(path / "checkpoint.pt", plan, model, pool)
        require(model.digest() == result["digest"], path)
        t, subjects, paired = study.diagnostic()
        require(fp.compare(t, model, subjects, paired) == pairs[-1]["cases"], path)
    data = []
    for pair in pairs:
        step = pair["step"]
        item = curve[str(step)]
        if step > start:
            require(item["ticks"] == events[step - start - 1]["train_ticks"], path)
        cases = pair["cases"]
        require(
            [(c["scenario"], c["agent"], c["goal"]) for c in cases] == subjects
            and all(
                abs(c["reward_gap"] - 0.37375) < 1e-6
                and c["reward_gap"] + c["bootstrap_gap"] == c["target_gap"]
                for c in cases
            ),
            path,
        )
        probe = fp.summarize(cases)
        require(probe == item["paired"], path)
        extra = {}
        if step in special:
            trace = traces[str(step)]
            require([c["id"] for c in trace["cases"]] == [c.id for c in conflicts.fixtures()], path)
            require(
                trace == conflicts._report(trace["cases"])
                and trace["by_family"] == item["conflict"],
                path,
            )
            actor = actor_at(path, step, item["actor"])
            if replay:
                require(conflicts.evaluate(actor) == trace, path)
            extra = family_metrics(trace)
        data.append(
            {
                "mode": mode,
                "arm": arm,
                "seed": seed,
                "update": step,
                "ticks": item["ticks"],
                "val_teams": item["val"]["all"],
                "val_arrivals": item["val"]["individuals"],
                "fresh_teams": item.get("fresh", {}).get("all"),
                "capped_cost": item["val"]["capped_cost"],
                "val_blocked_fraction": item["val"]["blocked_per_decision"],
                **probe,
                **extra,
            }
        )
    return data


def audit(root, replay=False):
    data = []
    for mode, seeds in COHORTS.items():
        arms = {"fork": tuple(ARMS), "scratch": PRIMARY, "tape": ("anchor",)}[mode]
        for seed in seeds:
            baseline = root / ("scratch" if mode == "scratch" else "fork") / f"control-{seed}"
            ref = rows(baseline / "updates.jsonl")
            original = records.read(baseline / "run.json")["original"]
            first = records.read(baseline / "training.json")["curve"]["512"]
            for arm in arms:
                folder = root / mode / f"{arm}-{seed}"
                data += check_run(folder, mode, arm, seed, ref, original, replay)
                if mode != "scratch":
                    initial = records.read(folder / "training.json")["curve"]["512"]
                    require(
                        all(first[k] == initial[k] for k in ("actor", "val", "fresh", "conflict")),
                        folder,
                    )
    return data


def csv_text(data):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="restore final checkpoints and replay conflict policies",
    )
    args = parser.parse_args()
    study.ablate.init()
    data = audit(args.root, args.replay)
    text = csv_text(data)
    if args.build:
        with args.build.open("x") as dest:
            dest.write(text)
    else:
        require(text == (ROOT / "results/retirement.csv").read_text(), "summary CSV")
    print(
        f"Verified {len(data)} checkpoint evaluations in {sum(d['update'] == 512 for d in data)} runs"
    )
