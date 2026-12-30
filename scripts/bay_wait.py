"""Follow-up diagnostic. Separate physical waits from blocked commands on the same maps."""

import argparse
import csv
import io
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.world import MOVES
from scripts import bay_eval, bay_practice, bay_train, conflicts
from scripts.retire_report import require, rows

POCKET = tuple(c for c in conflicts.fixtures() if c.family == "pocket")


class WaitAtWall:
    """Execution-only intervention. No teammate commands, fixture flags or future actions."""

    def __init__(self, actor):
        self.actor = actor
        self.indices = torch.as_tensor(12 + 5 * MOVES[:, 0] + MOVES[:, 1])

    def tick(self, obs, prev, hidden=None):
        q, h = self.actor.tick(obs, prev, hidden)
        command = q.argmax(-1)
        wall = obs[..., :25].gather(-1, self.indices[command].unsqueeze(-1)).squeeze(-1).bool()
        chosen = command.masked_fill(wall, 0)
        return torch.zeros_like(q).scatter_(-1, chosen[..., None], 1), h


def relabel(case, old):
    trace = old["trace"]
    commands = [a.copy() for a in trace["actions"]]
    for actions, xy in zip(commands, trace["positions"][:-1], strict=True):
        for i, command in enumerate(actions):
            if tuple(MOVES[command] + xy[i]) not in case.free:
                actions[i] = 0
    actual = conflicts.replay(case, commands)
    for key in ("positions", "arrival_ticks", "team_success", "pair_success", "capped_cost"):
        require(trace[key] == actual[key], case.id)
    stats = bay_eval.score(case, actual)
    require(
        stats["pair_blocks"] == old["stats"]["pair_blocks"] - old["stats"]["wall_blocks"], case.id
    )
    return stats


def analyze(root):
    data = []
    for group, step in (("shelves", 2400), ("practice", 2912)):
        for arm in bay_practice.ARMS:
            for seed in bay_train.SEEDS:
                name = f"{arm}-{seed}"
                path = root / "scores" / group / name
                require(records.verify(path)["source_matches"], path)
                original = [r for r in rows(path / f"{step}-on.jsonl") if r["family"] == "pocket"]
                actor = bay_eval.load(root / group / name, step)
                radio = bay_train.config(arm, seed)["heading"]
                live = bay_eval.trials(WaitAtWall(actor), radio, POCKET)
                for case, r, new in zip(POCKET, original, live, strict=True):
                    require(case.id == r["id"] == new["id"], name)
                    replay = relabel(case, r)
                    row = {"group": group, "arm": arm, "seed": seed, "case": case.id}
                    for key, stats in (
                        ("original", r["stats"]),
                        ("tape", replay),
                        ("live", new["stats"]),
                    ):
                        for metric in (
                            "team",
                            "early_team",
                            "early_pass_team",
                            "clean",
                            "pair_blocks",
                            "wall_blocks",
                        ):
                            row[key + "_" + metric] = stats[metric]
                    data.append(row)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    bay_train.ablate.init()
    text = analyze(args.root)
    if args.build:
        with args.build.open("x") as f:
            f.write(text)
    else:
        require(text == (ROOT / "results/bay-wait.csv").read_text(), "wait diagnostics")
    print("Verified all 384 wall-to-wait comparisons")
