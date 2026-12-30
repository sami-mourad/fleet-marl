"""Sandwich the continuing discounted task return using only realized validation arrivals."""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.learner import GAMMA
from scripts import qmix_probe as p
from scripts.retire_report import actor_at, require


def bounds(reward, active, gamma=GAMMA):
    """External truncation leaves only a nonnegative tail, paid at most once per live slot."""
    lower = reward @ (gamma ** np.arange(reward.shape[1]))
    upper = lower + gamma ** reward.shape[1] * active.mean(-1)
    return lower, upper


def inspect(folder, mode, arm, seed, step):
    training = records.read(folder / "training.json")
    item = training["curve"][str(step)]
    actor = actor_at(folder, step, item["actor"])
    task = p.Task()
    keys = [(i, 1000 + i, step) for i in range(100)]
    rows, _ = p.collect_batch(task, actor, keys, 0, "val")
    p.validate(task, rows, keys, "val")
    teams = int(rows["terminal"].any(1).sum())
    arrivals = int(rows["arrived"].sum())
    require(teams == item["val"]["all"] and arrivals == item["val"]["individuals"], folder)
    lo, hi = bounds(rows["reward"], rows["alive"][:, -1])
    arrivals_by_tick = rows["arrived"].sum((0, 2)).tolist()
    return {
        "mode": mode,
        "arm": arm,
        "seed": seed,
        "update": step,
        "val_teams": teams,
        "val_arrivals": arrivals,
        "lower": float(lo.mean()),
        "upper": float(hi.mean()),
        "mean_ticks": float(rows["valid"].sum(1).mean()),
        "chose_goal": item["paired"]["chose_goal"],
        "target_gap": item["paired"]["target_gap"],
        "target_prefers_wait": item["paired"]["target_prefers_wait"],
        "fresh_teams": item.get("fresh", {}).get("all"),
        "crossing": item.get("conflict", {}).get("crossing", {}).get("team_successes"),
        "pocket": item.get("conflict", {}).get("pocket", {}).get("team_successes"),
        **{f"tick_{i + 1}": count for i, count in enumerate(arrivals_by_tick)},
    }


def study(root):
    data = []
    for mode, arms, seeds, steps in (
        ("fork", ("control", "anchor"), range(10, 16), (512, 1200, 2400)),
        ("scratch", ("control", "anchor"), range(16, 22), (512, 1200, 2400)),
        ("late", ("anchor",), range(10, 16), (1200, 2400)),
    ):
        for arm in arms:
            for seed in seeds:
                folder = root / mode / f"{arm}-{seed}"
                require(records.verify(folder)["source_matches"], folder)
                for step in steps:
                    data.append(inspect(folder, mode, arm, seed, step))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    text = study(args.root)
    if args.build:
        with args.build.open("x") as dest:
            dest.write(text)
    else:
        require((ROOT / "results/return-window.csv").read_text() == text, "return bounds")
    print("Validation replays verified")
