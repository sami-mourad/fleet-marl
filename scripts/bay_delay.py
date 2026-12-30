"""Test when the two trained heading policies use their alerts, with weights held fixed."""

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import bay_eval, bay_train
from scripts.retire_report import require, rows

CONDITIONS = ("first_only", "skip_first", "lag_one")


class Receiver:
    """Gate the decoded Boolean on the receiver side. Collection begins with fresh memory."""

    def __init__(self, actor, condition):
        if condition not in CONDITIONS:
            raise ValueError("unknown alert schedule")
        self.actor = actor
        self.condition = condition
        self.previous = None

    def tick(self, obs, prev, hidden=None):
        data = obs.clone()
        reset = hidden is None
        if self.condition == "lag_one":
            data[..., -1] = 0 if reset else self.previous
            self.previous = obs[..., -1].clone()
        elif (self.condition == "first_only") != reset:
            data[..., -1] = 0
        return self.actor.tick(data, prev, hidden)


def analyze(root):
    data = []
    for group, step in (("shelves", 2400), ("practice", 2912)):
        for arm in ("radio", "both"):
            for seed in bay_train.SEEDS:
                name = f"{arm}-{seed}"
                actor = bay_eval.load(root / group / name, step)
                folder = root / "scores" / group / name
                inputs = {m: rows(folder / f"{step}-{m}.jsonl") for m in ("on", "muted")}
                for mode in CONDITIONS:
                    inputs[mode] = bay_eval.trials(Receiver(actor, mode), True)
                for j, case in enumerate(bay_eval.CASES):
                    if case.pocket is None:
                        continue
                    row = {
                        "group": group,
                        "arm": arm,
                        "seed": seed,
                        "case": case.id,
                        "family": case.family,
                    }
                    for mode, records in inputs.items():
                        result = records[j]
                        require(result["id"] == case.id, case.id)
                        # Removing all first-frame alerts must reproduce the muted first action.
                        ref = inputs["on" if mode in ("on", "first_only") else "muted"][j]
                        require(
                            result["trace"]["actions"][0] == ref["trace"]["actions"][0], case.id
                        )
                        for k in ("team", "early_team", "clean"):
                            row[mode + "_" + k] = result["stats"][k]
                    data.append(row)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path)
    args = parser.parse_args()
    bay_train.ablate.init()
    content = analyze(args.root)
    if args.build:
        with args.build.open("x") as f:
            f.write(content)
    else:
        require((ROOT / "results/bay-delay.csv").read_text() == content, "delay table")
    print("Verified 1,152 matched receiver comparisons")
