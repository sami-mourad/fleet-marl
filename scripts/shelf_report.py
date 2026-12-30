"""Evaluate the locked policies and the archived immediate-reward control on shelf conflicts."""

import argparse
import csv
import io
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from scripts import conflicts
from scripts import qmix_probe as p
from scripts import shelf_challenge as challenge
from scripts.retire_report import actor_at, require


def actors(root, folder, source):
    for cohort, seeds in (("fork", range(10, 16)), ("scratch", range(16, 22))):
        for arm in ("anchor", "control"):
            for seed in seeds:
                path = root / cohort / f"{arm}-{seed}"
                require(records.verify(path)["source_matches"], path)
                training = records.read(path / "training.json")
                for step in (512, 1200, 2400):
                    if cohort == "fork" and arm == "anchor" and step == 512:
                        continue  # Same actor as the pre-intervention control.
                    expected = training["curve"][str(step)]["actor"]
                    yield (cohort, arm, seed, step), actor_at(path, step, expected)
    for seed in range(10, 16):
        path = folder / f"immediate-{seed}.pt"
        if source:
            old = source / "stability" / f"immediate-{seed}"
            require(records.verify(old)["source_matches"], old)
            result = records.read(old / "result.json")
            require(result["name"] == "immediate" and result["seed"] == seed, old)
            expected = result["curve"]["1200"]["actor"]
            path.write_bytes((old / "actor.pt").read_bytes())
        else:
            expected = records.read(folder / "run.json")["old_actors"][str(seed)]
        actor = p.Actor(p.Task()).eval()
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        require(p.actor_hash(actor) == expected, path)
        yield ("fork", "immediate", seed, 1200), actor


def summarize(key, actor, report):
    cohort, arm, seed, step = key
    for family in challenge.FAMILIES:
        selected = [c for c in report["cases"] if c["family"] == family]
        successful = [c for c in selected if c["team_success"]]
        require(len(selected) == 32 and all(c["pair_extra_ticks"] > 0 for c in successful), key)
        if family == "detour":
            require(all(c["pair_detour"] for c in successful), key)
        yield {
            "cohort": cohort,
            "arm": arm,
            "seed": seed,
            "step": step,
            "family": family,
            "n": len(selected),
            "teams": len(successful),
            "pairs": sum(c["pair_success"] for c in selected),
            "arrivals": sum(c["individual_arrivals"] for c in selected),
            "success_no_pair_blocks": sum(not c["pair_blocked"] for c in successful),
            "success_any_pair_wait": sum(bool(c["pair_waits"]) for c in successful),
            "success_detours": sum(c["pair_detour"] for c in successful),
            "actor": p.actor_hash(actor),
        }


def study(root, source=None, output=None):
    folder = root / "shelves"
    scripts = {
        s: records.sha(ROOT / "scripts" / s)
        for s in ("shelf_report.py", "shelf_challenge.py", "retire_report.py", "conflicts.py")
    }
    if source:
        folder.mkdir(exist_ok=False)
    else:
        require(records.verify(folder)["source_matches"], folder)
        require(records.read(folder / "run.json")["scripts"] == scripts, folder)
    cases = challenge.generate()

    def receipt(file, values):
        if source:
            records.write(folder / file, values)
        else:
            require(records.read(folder / file) == values, file)

    receipt("cases.json", cases)
    receipt("witnesses.json", challenge.verify(cases))
    data = []
    old = {}
    for key, actor in actors(root, folder, source):
        report = challenge.evaluate(actor, cases)
        receipt("-".join(map(str, key)) + ".json", report)
        if key[1] == "immediate":
            old[str(key[2])] = p.actor_hash(actor)
            receipt(f"custom-immediate-{key[2]}.json", conflicts.evaluate(actor))
        data.extend(summarize(key, actor, report))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if source:
        records.write(
            folder / "run.json",
            {
                "source": records.source_hashes(),
                "scripts": scripts,
                "versions": records.packages(),
                "machine": records.machine(),
                "old_actors": old,
            },
        )
        records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
        with output.open("x") as f:
            f.write(stream.getvalue())
    else:
        require((ROOT / "results/shelf.csv").read_text() == stream.getvalue(), "shelf CSV")
    print(len(data) // 2, "policies checked across", len(cases), "shelf conflicts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, help="prior collapse evidence, for building")
    parser.add_argument("--build", type=Path)
    a = parser.parse_args()
    if bool(a.source) != bool(a.build):
        parser.error("--source and --build are used together")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study(a.root, a.source, a.build)
