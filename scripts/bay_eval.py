"""Score entry, passage, blocking and completion on matched, frozen CPU actors."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.world import MOVES, validate
from scripts import bay_cases, bay_train, collapse, conflicts
from scripts import bay_policy as bp
from scripts import qmix_probe as p

CASES = conflicts.fixtures() + bay_cases.fixtures()
FAMILIES = conflicts.FAMILIES + bay_cases.FAMILIES


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0] + 1) if len(indices) else None


def before(event, block):
    return event is not None and (block is None or event < block)


def score(case, trace):
    """Ticks are one-based. Even simultaneous entry and a failed pair move is too late."""
    xy = np.asarray(trace["positions"])[:, :2]
    moves = np.asarray(trace["actions"])[:, :2]
    blocked = (moves != 0) & (xy[1:] == xy[:-1]).all(-1)
    if int(blocked.sum()) != trace["pair_blocked"]:
        raise ValueError("inconsistent retirement actions")
    free = np.zeros((11, 11), bool)
    for r, c in case.free:
        free[r + 1, c + 1] = True
    wanted = xy[:-1] + MOVES[moves] + 1
    wall = blocked & ~free[wanted[..., 0], wanted[..., 1]]
    first_block = first(blocked.any(-1))
    jam = first((blocked & ~wall).any(-1))
    out = {
        "first_block": first_block,
        "first_traffic_block": jam,
        "pair_blocks": trace["pair_blocked"],
        "wall_blocks": int(wall.sum()),
        "team": int(trace["team_success"]),
        "pair": int(trace["pair_success"]),
        "clean": int(trace["team_success"] and first_block is None),
        "team_clean": int(trace["team_success"] and not trace["blocked"]),
        "any_wait": int(trace["pair_waits"] > 0),
    }
    if case.pocket is None:
        return out
    inside = (xy[1:] == case.pocket).all(-1)
    entry = first(inside.any(-1))
    # Sign of projection onto the original aisle. Projection of the bay is its mouth.
    axis = xy[0, 1] - xy[0, 0]
    order = (xy[1:, 1] - xy[1:, 0]) @ axis
    passage = first(order < 0)
    passing_occupant = bool(passage and inside[passage - 1].any())
    if trace["team_success"] and (entry is None or passage is None or passage < entry):
        raise ValueError("impossible passing-bay completion")
    early = before(entry, first_block)
    out.update(
        entry_tick=entry,
        pass_tick=passage,
        entered=int(entry is not None),
        tick_one=int(entry == 1),
        early=int(early),
        early_team=int(early and trace["team_success"]),
        before_traffic_team=int(before(entry, jam) and trace["team_success"]),
        pass_before_block=int(before(passage, first_block) and passing_occupant),
        early_pass_team=int(
            before(passage, first_block) and passing_occupant and trace["team_success"]
        ),
        explicit_hold=int(bool(((moves[1:] == 0) & inside[:-1]).any())),
        held_with_block=int(bool((blocked[1:] & inside[:-1]).any())),
    )
    return out


def trace_of(case, row):
    n = int(row["valid"].sum())
    pos = np.rint(row["state"][: n + 1, 81:89] * 9).astype(int).reshape(-1, 4, 2)
    arrivals = [first(row["arrived"][:, i]) for i in range(4)]
    if pos[0].tolist() != [list(p) for p in case.starts]:
        raise ValueError("bad case assignment")
    trace = conflicts._outcome(case, pos.tolist(), row["action"][:n].tolist(), arrivals)
    if trace["blocked"] != row["blocked"].sum():
        raise ValueError("trace and simulator disagree")
    return trace


def trials(actor, radio, cases=CASES):
    specs = [(i, 42, 0) for i in range(len(cases))]
    rows = bp.collect(actor, specs, 0, radio, cases=cases)
    signals = bp.messages(rows) if radio else None
    results = []
    for j, (row, case) in enumerate(zip(rows, cases, strict=True)):
        trace = trace_of(case, row)
        n = len(trace["actions"])
        stats = score(case, trace)
        results.append(
            {
                "id": case.id,
                "family": case.family,
                "stats": stats,
                "trace": trace,
                "bits": bp.payload(row.reshape(1)) if radio else 0,
                "received": signals[j, :n].astype(int).tolist() if radio else [],
            }
        )
    return results


def summary(cases):
    result = {}
    for family in dict.fromkeys(c["family"] for c in cases):
        group = [r for r in cases if r["family"] == family]
        keys = [
            k for k in group[0]["stats"] if not k.startswith("first_") and not k.endswith("_tick")
        ]
        result[family] = {
            "n": len(group),
            "bits": sum(r["bits"] for r in group),
            **{k: sum(r["stats"][k] for r in group) for k in keys},
        }
    return result


def validation(actor, radio, step):
    specs = [(i, 1000 + i, step) for i in range(100)]
    rows = bp.collect(actor, specs, 0, radio, "val")
    validate(bp.TASK, rows, specs, "val")
    return {
        "teams": int(rows["terminal"].any(1).sum()),
        "arrivals": int(rows["arrived"].sum()),
        "bits": bp.payload(rows) if radio else 0,
        "ticks": int(rows["valid"].sum()),
        "cases": [collapse.outcome(row) for row in rows],
    }


def load(folder, step):
    if not records.verify(folder)["source_matches"]:
        raise ValueError("training source changed")
    run = records.read(folder / "run.json")
    result = records.read(folder / "training.json")
    plan = result["plan"]
    if plan != run["plan"] or any(
        run["scripts"].get(k) != v for k, v in bay_train.hashes().items()
    ):
        raise ValueError("training configuration changed")
    actor = bp.actor_for(plan["policy"], plan["seed"]).eval()
    actor.load_state_dict(
        torch.load(folder / f"actor-{step}.pt", weights_only=True, map_location="cpu")
    )
    if p.actor_hash(actor) != result["snapshots"][str(step)]["actor"]:
        raise ValueError("actor changed")
    return actor


def evaluate(folder, dest):
    train = records.read(folder / "training.json")
    plan = train["plan"]
    dest.mkdir(parents=True, exist_ok=False)
    records.write(
        dest / "run.json",
        {
            "scripts": {"bay_eval.py": records.sha(Path(__file__))},
            "source": records.source_hashes(),
            "plan": plan,
            "training_manifest": records.sha(folder / "manifest.json"),
            "fixtures": bay_cases.fingerprint(),
        },
    )
    results = []
    for step in sorted(map(int, train["snapshots"])):
        actor = load(folder, step)
        for mode in ["on", "muted"] if plan["heading"] and step == plan["updates"] else ["on"]:
            radio = bool(mode == "on" and plan["heading"])
            cases = trials(actor, radio)
            val = validation(actor, radio, step) if step == plan["updates"] else None
            label = f"{step}-{mode}"
            with (dest / f"{label}.jsonl").open("x") as stream:
                for item in cases:
                    collapse.line(stream, item)
            if val:
                records.write(dest / f"{label}-val.json", val.pop("cases"))
            results.append({"step": step, "mode": mode, "val": val, "families": summary(cases)})
    records.write(dest / "result.json", results)
    records.write(dest / "manifest.json", {"files": records.artifacts(dest)})
    r = next(x for x in results if x["step"] == plan["updates"] and x["mode"] == "on")
    z = r["families"]["pocket"]
    print(folder.name, r["val"]["teams"], z["team"], z["early_team"], z["clean"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=("shelves", "practice", "longer"))
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=bay_train.SEEDS, default=list(bay_train.SEEDS)
    )
    args = parser.parse_args()
    bay_train.ablate.init()
    for path in sorted((args.root / args.group).iterdir()):
        if int(path.name.split("-")[-1]) in args.seeds:
            evaluate(path, args.root / "scores" / args.group / path.name)


if __name__ == "__main__":
    main()
