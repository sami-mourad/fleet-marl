"""Audit the static action comparison and reconstruct paired tables from trajectories."""

import argparse
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.world import MOVES
from scripts import ablate, bay_cases, bay_eval, bay_practice, wall_cases, wall_credit
from scripts import bay_policy as bp
from scripts import qmix_probe as probe
from scripts import wall_eval as we
from scripts import wall_policy as wp
from scripts import wall_train as wt
from scripts.bay_report import write_csv
from scripts.retire_report import rows

ARMS = (*wp.ARMS, "credit")
COMPARISONS = (
    ("raw/raw", "raw/wait"),
    ("raw/raw", "raw/mask"),
    ("raw/raw", "wait/wait"),
    ("raw/raw", "mask/mask"),
    ("raw/wait", "wait/wait"),
    ("raw/mask", "mask/mask"),
    ("wait/wait", "mask/mask"),
    ("wait/wait", "bridge/mask"),
    ("bridge/mask", "mask/mask"),
    ("raw/wait", "mask/mask"),
    ("wait/wait", "credit/wait"),
    ("raw/wait", "credit/wait"),
)
GROUPS = ("fresh", "pocket", "transfer", "crossing", "validation")
BINARY = (
    "team",
    "team_clean",
    "early_team",
    "yield_clean",
    "clean_native_hold",
    "unaided",
    "all_clean_yield",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid wall study evidence {label}")


def expected(seed):
    pool = probe.Replay(wp.T, seed, 15, 4)
    events = []
    for step in range(1, wt.END + 1):
        pool.count = 15 + step
        scenario = pool.expected(pool.count - 1, 1)[0][1]
        practice = step > wt.FORK and (step - 1) % 4 >= 2
        case = bay_practice.template(scenario).id if practice else None
        events.append((pool.sample(16).tolist(), scenario, case))
    return events


def check_events(events, plan):
    ticks = 0
    for step, (event, (ids, scenario, case)) in enumerate(zip(events, plan, strict=True), 1):
        if (step - 1) % 4 == 0:
            eps = None if step == 1 else max(0.05, 1 - ticks / 10000)
            actor = event["policy"]
        require(
            event["step"] == step
            and event["ids"] == ids
            and event["scenario"] == scenario
            and event["case"] == case
            and event["bits"] == 0
            and event["policy"] == actor
            and 0.05 <= event["epsilon"] <= 1
            and (eps is None or eps == event["epsilon"])
            and ticks < event["train_ticks"] <= ticks + (384 if step == 1 else 24)
            and 0 <= event["greedy_walls"] <= event["decisions"] <= 96
            and 16 <= event["sampled_ticks"] <= 384
            and all(
                math.isfinite(event[k]) and event[k] >= 0 for k in ("loss", "grad_norm", "abs_td")
            ),
            f"update {step}",
        )
        ticks = event["train_ticks"]


def check_train(folder, arm, seed, draws, initial):
    credit = arm == "credit"
    module = wall_credit if credit else wt
    plan = wall_credit.config(seed) if credit else wt.config(arm, seed)
    run = records.read(folder / "run.json")
    info = records.read(folder / "training.json")
    require(
        records.verify(folder)["source_matches"]
        and run["initial"] == initial
        and info["plan"] == run["plan"] == plan
        and run["scripts"] == module.hashes()
        and run["plan_sha256"] == records.sha(module.PLAN),
        folder,
    )
    events = rows(folder / "updates.jsonl")
    check_events(events, draws)
    snapshots = info["snapshots"]
    require(set(snapshots) == {"512", "1200", "2400", "2912"}, folder)
    for key, s in snapshots.items():
        step = int(key)
        require(
            s["ticks"] == events[step - 1]["train_ticks"]
            and s["bits"] == 0
            and (step == wt.END or s["actor"] == events[step]["policy"]),
            folder,
        )
    return events


def historical(root, archive, seed, events):
    name = f"raw-{seed}"
    snap = records.read(root / "fits" / name / "training.json")["snapshots"]
    for group, start, end in (("shelves", 0, wt.FORK), ("practice", wt.FORK, wt.END)):
        previous = archive / group / f"plain-{seed}"
        oldscores = archive / "scores" / group / previous.name
        for path in (previous, oldscores):
            require(records.verify(path)["source_matches"], path)
        for a, b in zip(events[start:end], rows(previous / "updates.jsonl"), strict=True):
            require(all(a[k] == v for k, v in b.items()), (name, a["step"]))
        for k, v in records.read(previous / "training.json")["snapshots"].items():
            require(snap[k] == v, (name, k))
        new = root / "scores" / name
        old = rows(oldscores / f"{end}-on.jsonl")
        require(
            [r["trace"] for r in old]
            == [r["trace"] for r in rows(new / f"{end}-raw.jsonl")[: len(bay_eval.CASES)]],
            old[0]["id"],
        )
        for a, b in zip(
            records.read(new / f"{end}-raw-val.json"),
            records.read(oldscores / f"{end}-on-val.json"),
            strict=True,
        ):
            require(all(a[k] == v for k, v in b.items()), name)


def check_scores(data, val, mode):
    for c, r in zip(we.CASES, data, strict=True):
        require(
            c.id == r["id"] == r["trace"]["id"]
            and c.family == r["family"]
            and r["stats"] == we.score(c, r["trace"], r["proposals"], mode),
            c.id,
        )
    require([r["seed"] for r in val] == list(range(1000, 1100)), "validation order")
    for r in val:
        require(
            sum(r["actions"]) == r["decisions"]
            and r["csr"] == int(r["arrivals"] == 4)
            and r["interventions"] == (0 if mode == "raw" else r["wall_proposals"])
            and 0 <= r["wall_proposals"] <= r["decisions"],
            r["seed"],
        )


def by_group(data, val):
    outputs = {}
    for c, r in zip(we.CASES, data, strict=True):
        family = r["family"]
        group = (
            "fresh"
            if family in wall_cases.FAMILIES
            else "transfer"
            if family in bay_cases.FAMILIES
            else family
        )
        stats = {
            k: v
            for k, v in r["stats"].items()
            if not k.startswith("first_") and not k.endswith("_tick")
        }
        if group == "fresh":
            # Post hoc opening diagnostics. A joint request for the same free cell
            # can pass both static masks and still block both robots.
            first = r["trace"]["actions"][0][:2]
            stats["both_request_mouth"] = int(
                all(
                    a != 0 and tuple(xy + MOVES[a]) == c.junction
                    for xy, a in zip(c.starts[:2], first, strict=True)
                )
            )
            stats["both_wait_at_reset"] = int(first == [0, 0])
            stats["pair_block_first_two"] = int(r["stats"]["first_block"] in (1, 2))
            stats["pair_traffic_episode"] = int(r["stats"]["first_traffic_block"] is not None)
        outputs.setdefault(group, []).append(stats)
        if group == "fresh":
            outputs.setdefault(family, []).append(stats)
    outputs["validation"] = [
        {
            "team": v["csr"],
            "team_clean": int(v["csr"] and not v["blocked"]),
            "ticks": v["ticks"],
            "decisions": v["decisions"],
            "all_blocks": v["blocked"],
            "wall_proposals": v["wall_proposals"],
            "interventions": v["interventions"],
            "arrivals": v["arrivals"],
            "waits": v["actions"][0],
        }
        for v in val
    ]
    return outputs


def counts(group):
    return {"n": len(group), **{k: sum(r[k] for r in group) for k in group[0]}}


def paired(seed, comparisons):
    results = []
    for a, b in COMPARISONS:
        for group in GROUPS:
            left, right = comparisons[a][group], comparisons[b][group]
            for metric in BINARY:
                if metric not in left[0]:
                    continue
                delta = [y[metric] - x[metric] for x, y in zip(left, right, strict=True)]
                results.append(
                    {
                        "seed": seed,
                        "group": group,
                        "reference": a,
                        "alternative": b,
                        "metric": metric,
                        "n": len(delta),
                        "gains": delta.count(1),
                        "losses": delta.count(-1),
                        "delta": sum(delta),
                    }
                )
    return results


def audit_seed(root, seed, archive, replay):
    draws = expected(seed)
    initial = bp.learner("plain", seed).digest()
    summary, base, layouts, comparisons = [], [], [], {}
    for arm in ARMS:
        folder = root / "fits" / f"{arm}-{seed}"
        scores = root / "scores" / folder.name
        events = check_train(folder, arm, seed, draws, initial)
        if arm == "raw" and archive:
            historical(root, archive, seed, events)
        if arm == "credit":
            require(
                events[0]["raw"]
                == rows(root / "fits" / f"wait-{seed}" / "updates.jsonl")[0]["raw"],
                "first collection",
            )
        require(
            records.verify(scores)["source_matches"]
            and records.read(scores / "run.json") == we.receipt(folder, arm, seed),
            scores,
        )
        schedule = we.schedule(arm) if arm != "credit" else [(wt.FORK, "wait"), (wt.END, "wait")]
        for step, mode in schedule:
            data = rows(scores / f"{step}-{mode}.jsonl")
            val = records.read(scores / f"{step}-{mode}-val.json")
            check_scores(data, val, mode)
            if replay:
                actor = bay_eval.load(folder, step)
                require(
                    data == we.trials(actor, mode) and val == we.validation(actor, mode, step),
                    (scores, step, mode),
                )
            groups = by_group(data, val)
            for group, items in groups.items():
                row = {"train": arm, "execute": mode, "seed": seed, "group": group, **counts(items)}
                if group in GROUPS:
                    (summary if step == wt.END else base).append(row)
                elif step == wt.END:
                    layouts.append(row)
            if step == wt.END:
                comparisons[f"{arm}/{mode}"] = groups
    print("checked", seed, "including actor replay" if replay else "", flush=True)
    return {
        "wall.csv": summary,
        "wall-shelves.csv": base,
        "wall-layouts.csv": layouts,
        "wall-paired.csv": paired(seed, comparisons),
    }


def build(root, archive, output, jobs, replay):
    require(wall_cases.fingerprint() in wt.PLAN.read_text(), "holdout changed")
    products = {}
    with ProcessPoolExecutor(
        jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as workers:
        tasks = [workers.submit(audit_seed, root, s, archive, replay) for s in wt.SEEDS]
        for task in tasks:
            for name, data in task.result().items():
                products.setdefault(name, []).extend(data)
    if output:
        output.mkdir(parents=True, exist_ok=False)
    for name, data in products.items():
        csv = write_csv(data)
        if output:
            (output / name).write_text(csv)
        else:
            require((ROOT / "results" / name).read_text() == csv, name)
        print(name, len(data))
    if archive:
        print("Reproduced 17,472 baseline updates, snapshot digests and historical evaluations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, help="optional prior bay-evidence folder")
    parser.add_argument(
        "--build", type=Path, help="new output folder, otherwise compare shipped tables"
    )
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 7))
    a = parser.parse_args()
    build(a.root, a.archive, a.build, a.jobs, a.replay)
