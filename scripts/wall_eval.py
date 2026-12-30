"""Cross frozen GRU actors with three execution rules on locked POGEMA fixtures."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.world import MOVES
from scripts import ablate, bay_cases, bay_eval, collapse, wall_cases
from scripts import wall_policy as wp
from scripts import wall_train as train

CASES = bay_eval.CASES + wall_cases.fixtures()


def schedule(arm):
    primary = "mask" if arm == "bridge" else arm
    return [(train.FORK, primary), *((train.END, mode) for mode in wp.RULES)]


def score(case, trace, proposals, mode):
    """Audit the dispatched command separately from the highest unmasked logit."""
    stats = bay_eval.score(case, trace)
    a = np.asarray(trace["actions"])
    p = np.asarray(proposals)
    xy = np.asarray(trace["positions"][:-1])
    if (
        mode not in wp.RULES
        or p.shape != a.shape
        or p.dtype.kind not in "iu"
        or ((p < 0) | (p > 4)).any()
    ):
        raise ValueError("invalid action proposals")
    live = np.arange(len(p))[:, None] < [t or 24 for t in trace["arrival_ticks"]]
    free = np.zeros((11, 11), bool)
    for r, c in case.free:
        free[r + 1, c + 1] = True

    def walls(commands):
        requested = xy + MOVES[commands] + 1
        return ~free[requested[..., 0], requested[..., 1]]

    bad = walls(p)
    change = p != a
    if (
        p[~live].any()
        or a[~live].any()
        or (mode == "raw" and change.any())
        or (mode != "raw" and (not np.array_equal(change, bad) or walls(a).any()))
        or (mode == "wait" and a[change].any())
    ):
        raise ValueError("invalid intervention")
    pair = np.s_[:, :2]
    stats.update(
        wall_proposals=int(bad[pair].sum()),
        interventions=int(change[pair].sum()),
        forced_waits=int(((a == 0) & change)[pair].sum()),
        native_waits=int(((p == 0) & live)[pair].sum()),
        traffic_blocks=stats["pair_blocks"] - stats["wall_blocks"],
        decisions=int(live[pair].sum()),
        ticks=len(a),
        all_blocks=trace["blocked"],
    )
    if case.pocket is None:
        return stats
    hold = (xy[pair] == case.pocket).all(-1) & (a[pair] == 0)
    clean = bool(stats["clean"] and stats["early_pass_team"])
    native = False
    if clean:
        at = stats["pass_tick"] - 1
        if not hold[at].any():
            raise ValueError("missing wait at passage")
        native = bool((hold[at] & (p[at, :2] == 0)).any())
    stats.update(
        yield_clean=int(clean),
        unaided=int(clean and not bad[pair].any()),
        all_clean_yield=int(clean and stats["team_clean"]),
        clean_native_hold=int(native),
        native_holds=int((hold & (p[pair] == 0)).sum()),
        assisted_holds=int((hold & (p[pair] != 0)).sum()),
        passed=int(stats["pass_tick"] is not None),
    )
    return stats


def trials(actor, mode, cases=CASES):
    specs = [(i, 42, 0) for i in range(len(cases))]
    rows, greedy = wp.collect(actor, specs, 0, mode, cases=cases)
    data = []
    for c, row, choices in zip(cases, rows, greedy, strict=True):
        trace = bay_eval.trace_of(c, row)
        proposals = choices[: len(trace["actions"])].tolist()
        data.append(
            {
                "id": c.id,
                "family": c.family,
                "proposals": proposals,
                "trace": trace,
                "stats": score(c, trace, proposals, mode),
            }
        )
    return data


def validation(actor, mode, step):
    specs = [(i, i + 1000, step) for i in range(100)]
    rows, proposals = wp.collect(actor, specs, 0, mode, "val")
    return [
        {
            **collapse.outcome(r),
            "wall_proposals": int(w.sum()),
            "interventions": int((p != r["action"]).sum()),
        }
        for r, p, w in zip(rows, proposals, wp.wall_moves(rows, proposals), strict=True)
    ]


def receipt(folder, arm, seed):
    return {
        "train": arm,
        "seed": seed,
        "source": records.source_hashes(),
        "scripts": {
            file.name: records.sha(file)
            for file in (Path(__file__), Path(wall_cases.__file__), Path(bay_eval.__file__))
        },
        "training_manifest": records.sha(folder / "manifest.json"),
        "fresh": wall_cases.fingerprint(),
        "prior": bay_cases.fingerprint(),
    }


def check_fit(folder, arm, seed):
    run = records.read(folder / "run.json")
    if not (
        records.verify(folder)["source_matches"]
        and run["plan"] == train.config(arm, seed)
        and run["scripts"] == train.hashes()
        and run["plan_sha256"] == records.sha(train.PLAN)
        and wall_cases.fingerprint() in train.PLAN.read_text()
    ):
        raise ValueError("training or test specification mismatch")


def evaluate(root, arm, seed):
    folder = root / "fits" / f"{arm}-{seed}"
    check_fit(folder, arm, seed)
    dest = root / "scores" / folder.name
    dest.mkdir(parents=True, exist_ok=False)
    records.write(dest / "run.json", receipt(folder, arm, seed))
    for step, mode in schedule(arm):
        actor = bay_eval.load(folder, step)
        label = f"{step}-{mode}"
        data = trials(actor, mode)
        with (dest / f"{label}.jsonl").open("x") as f:
            for item in data:
                collapse.line(f, item)
        val = validation(actor, mode, step)
        records.write(dest / f"{label}-val.json", val)
        n = sum(r["stats"]["yield_clean"] for r in data if r["family"] in wall_cases.FAMILIES)
        print(
            folder.name,
            label,
            "validation",
            sum(r["csr"] for r in val),
            "clean fresh",
            n,
            flush=True,
        )
    records.write(dest / "manifest.json", {"files": records.artifacts(dest)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--seeds", type=int, choices=train.SEEDS, nargs="+", default=list(train.SEEDS)
    )
    parser.add_argument("--arms", choices=wp.ARMS, nargs="+", default=list(wp.ARMS))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("duplicate run")
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as workers:
        tasks = [workers.submit(evaluate, args.root, a, s) for s in args.seeds for a in args.arms]
        for task in tasks:
            task.result()
