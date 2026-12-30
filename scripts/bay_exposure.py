"""Census of local passing-bay cues in six final training replay rings. No fitting."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.world import MOVES, Task, layout
from scripts import conflicts, retire_study
from scripts import qmix_probe as probe

SEEDS = range(16, 22)
STEP = 2400
TASK = Task()
ROLES = ("A", "B")
GATES = (
    "aligned",
    "side",
    "through",
    "junction",
    "refuge",
    "opposed",
    "opposed_junction",
    "exact_A",
    "exact_B",
)


def templates():
    """Read the actual reset observations of both conflict agents in all eight variants."""
    cases = {}
    for case in conflicts.fixtures():
        if case.family != "pocket":
            continue
        env = conflicts._environment(case)
        try:
            obs, _ = env.reset()
            cases[case.id] = np.asarray(obs[:2], dtype="u1")
        finally:
            env.close()
    return cases


def windows(board):
    # POGEMA's empty_outside=True adds one solid ring, then one empty ring.
    padded = np.pad(np.pad(board, 1, constant_values=1), 1)
    return np.lib.stride_tricks.sliding_window_view(padded, (5, 5))


def direction(x):
    return int(np.flatnonzero((MOVES == x).all(-1))[0])


def cell(delta):
    return tuple(2 + delta)


def pose(wall, heading):
    """Classify each free cell and forward direction once, allowing either lateral side."""
    f = MOVES[heading]
    right = f[::-1] * [1, -1]
    sides = [s for s in (right, -right) if not wall[cell(s)]]
    aligned = not (wall[cell(f)] or wall[cell(2 * f)])
    side = aligned and bool(sides)
    through = side and not (wall[cell(-f)] or wall[cell(-2 * f)])
    junction = through and len(sides) == 1
    refuge = junction and all(wall[cell(sides[0] + m)] for m in (f, -f, sides[0]))
    return {
        "aligned": aligned,
        "side": side,
        "through": through,
        "junction": junction,
        "refuge": refuge,
        "sides": [direction(s) for s in sides],
    }


def geometry(board, patterns):
    grid = windows(board)
    poses = []
    for x, y in np.argwhere(board == 0):
        wall = grid[x, y]
        for heading in range(1, 5):
            target = cell(2 * MOVES[heading])
            flags = pose(wall, heading)
            for i, role in enumerate(ROLES):
                flags["wall_" + role] = any(
                    view[i, 2][target] and np.array_equal(wall, view[i, 0])
                    for view in patterns.values()
                )
            poses.append({"xy": [int(x), int(y)], "heading": heading, **flags})
    summary = {"poses": len(poses), "free_cells": len(poses) // 4}
    for key in (*GATES[:5], "wall_A", "wall_B"):
        summary[key] = sum(p[key] for p in poses)
    return summary, poses


def relative(action, heading, free_sides):
    if action == 0:
        return "wait"
    if action == heading:
        return "forward"
    if (MOVES[action] == -MOVES[heading]).all():
        return "back"
    return "side_open" if action in free_sides else "side_closed"


def contacts(rows, patterns, seed, draws):
    valid = rows["valid"][:, :, None] & rows["alive"][:, :-1]
    local = rows["obs"][:, :-1, :, :75].reshape(*valid.shape, 3, 5, 5)
    xy = np.rint(rows["state"][:, :-1, 81:89] * TASK.size).astype(int).reshape(*valid.shape, 2)
    walls = windows(layout(TASK, "train"))
    x, y = xy[valid].T
    if not np.array_equal(local[valid][:, 0], walls[x, y]) or rows["obs"][..., -1].any():
        raise ValueError("unexpected local geometry or nonzero communication")
    blocked = rows["blocked"]
    prior = np.cumsum(blocked, axis=1) - blocked
    events = []
    for h, f in enumerate(MOVES[1:], 1):
        ahead, far = cell(f), cell(2 * f)
        i, j = far
        r, c = ahead
        match = valid & (local[..., 2, i, j] == 1) & (local[..., 1, i, j] == 1)
        match &= (local[..., 0, r, c] == 0) & (local[..., 1, r, c] == 0)
        for b, t, a in np.argwhere(match):
            view = local[b, t, a]
            flags = pose(view[0], h)
            peers = np.flatnonzero(valid[b, t] & (xy[b, t] == xy[b, t, a] + 2 * f).all(-1))
            if len(peers) != 1 or not flags["aligned"]:
                raise ValueError("peer or obstacle mismatch")
            peer = int(peers[0])
            free = [s for s in flags["sides"] if not view[1][cell(MOVES[s])]]
            gates = [g for g in GATES[:5] if flags[g] and (g == "aligned" or free)]
            if free and local[b, t, peer, 2][cell(-2 * f)]:
                gates.append("opposed")
                if flags["junction"]:
                    gates.append("opposed_junction")
            for index, role in enumerate(ROLES):
                if any(np.array_equal(view, pair[index]) for pair in patterns.values()):
                    gates.append("exact_" + role)
            episode = int(rows["episode"][b])
            action = int(rows["action"][b, t, a])
            events.append(
                {
                    "seed": seed,
                    "episode": episode,
                    "tick": int(t),
                    "agent": int(a),
                    "peer": peer,
                    "heading": h,
                    "gates": gates,
                    "action": action,
                    "relative": relative(action, h, free),
                    "blocked": bool(blocked[b, t, a]),
                    "peer_blocked": bool(blocked[b, t, peer]),
                    "prior": int(prior[b, t, a]),
                    "peer_prior": int(prior[b, t, peer]),
                    "draws": draws[episode],
                }
            )
    counts = {
        "episodes": len(rows),
        "active": int(valid.sum()),
        "reset": int(valid[:, 0].sum()),
        "no_prior": int((valid & (prior == 0)).sum()),
        "strict_before": int((valid & (prior == 0) & ~blocked).sum()),
        "sampled_episodes": sum(draws[int(i)] > 0 for i in rows["episode"]),
    }
    return counts, events


def tally(events):
    result = {}
    for gate in GATES:
        eligible = [e for e in events if gate in e["gates"]]
        clean = [e for e in eligible if not e["prior"]]
        before = [e for e in clean if not e["blocked"]]
        pair_clean = [e for e in clean if not e["peer_prior"]]
        pair_before = [e for e in pair_clean if not e["blocked"] and not e["peer_blocked"]]
        result[gate] = {
            "n": len(eligible),
            "reset": sum(e["tick"] == 0 for e in eligible),
            "episodes": len({(e["seed"], e["episode"]) for e in eligible}),
            "no_prior": len(clean),
            "pair_no_prior": len(pair_clean),
            "pair_strict_before": len(pair_before),
            "pair_no_prior_actions": dict(Counter(e["relative"] for e in pair_clean)),
            "pair_strict_actions": dict(Counter(e["relative"] for e in pair_before)),
            "strict_before": len(before),
            "sampled_copies": sum(e["draws"] for e in eligible),
            "all_actions": dict(Counter(e["relative"] for e in eligible)),
            "no_prior_actions": dict(Counter(e["relative"] for e in clean)),
            "strict_actions": dict(Counter(e["relative"] for e in before)),
        }
    return result


def load(folder, seed):
    if not records.verify(folder)["source_matches"]:
        raise ValueError("source mismatch")
    run = records.read(folder / "run.json")
    plan = retire_study.settings("anchor", seed, 0)
    if run["plan"] != plan or run["scripts"] != retire_study.sources() or run["stop"] != STEP:
        raise ValueError("unexpected training protocol")
    checkpoint = records.read(folder / "checkpoint.json")
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    if (
        probe.state_digest(state) != checkpoint["state"]
        or state["plan"] != plan
        or state["learner"]["steps"] != STEP
        or checkpoint["steps"] != STEP
    ):
        raise ValueError("checkpoint mismatch")
    replay = probe.Replay(TASK, seed, plan["prefill"], plan["worlds"])
    replay.load_state_dict(state["replay"])
    if replay.count != STEP + plan["prefill"] or replay.ticks != checkpoint["ticks"]:
        raise ValueError("wrong replay cursor")
    rows = replay.read(np.arange(replay.count - plan["capacity"], replay.count))
    draws = Counter()
    with (folder / "updates.jsonl").open() as stream:
        updates = [json.loads(line) for line in stream]
    if len(updates) != STEP:
        raise ValueError("incomplete update history")
    for step, event in enumerate(updates, 1):
        ids = event["ids"]
        stop = step + plan["prefill"]
        if (
            event["step"] != step
            or len(ids) != len(set(ids))
            or len(ids) != plan["batch"]
            or min(ids) < max(0, stop - plan["capacity"])
            or max(ids) >= stop
        ):
            raise ValueError("invalid draw or update sequence")
        draws.update(ids)
    cases = records.read(folder / "conflicts.json")[str(STEP)]["cases"]
    return rows, draws, {r["id"]: r for r in cases if r["family"] == "pocket"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="retirement study root containing scratch/")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    patterns = templates()
    template = next(c for c in conflicts.fixtures() if c.family == "pocket")
    pocket = np.ones((TASK.size, TASK.size), dtype=int)
    for point in template.free:
        pocket[point] = 0
    totals, all_events, cases = Counter(), [], []
    report = {"geometry": {}, "seeds": {}}
    with (args.out / "poses.jsonl").open("x") as f:
        for name, board in (("train", layout(TASK, "train")), ("pocket", pocket)):
            report["geometry"][name], poses = geometry(board, patterns)
            for entry in poses:
                f.write(json.dumps({"map": name, **entry}) + "\n")
    inputs = {}
    for seed in SEEDS:
        folder = args.source / "scratch" / f"anchor-{seed}"
        rows, draws, results = load(folder, seed)
        if set(results) != set(patterns):
            raise ValueError("pocket case mismatch")
        counts, events = contacts(rows, patterns, seed, draws)
        inputs[seed] = records.sha(folder / "manifest.json")
        all_events.extend(events)
        totals.update(counts)
        report["seeds"][seed] = {"denominators": counts, "counts": tally(events)}
        for key, pair in patterns.items():
            a = pair[0]
            h = direction((np.argwhere(a[2])[0] - 2) // 2)
            action = results[key]["actions"][0][0]
            cases.append(
                {
                    "seed": seed,
                    "case": key,
                    "action": action,
                    "relative": relative(action, h, pose(a[0], h)["sides"]),
                    "team": results[key]["team_success"],
                }
            )
    report["replay"] = {"denominators": dict(totals), "counts": tally(all_events)}
    report["fixture"] = {
        "resets": len(cases),
        "A_actions": dict(Counter(c["relative"] for c in cases)),
        "A_successes": dict(Counter(c["relative"] for c in cases if c["team"])),
    }
    records.write(
        args.out / "run.json",
        {
            "source": records.source_hashes(),
            "script": records.sha(Path(__file__)),
            "inputs": inputs,
            "versions": records.packages(),
            "threads": torch.get_num_threads(),
        },
    )
    for name, items in (("contacts", all_events), ("fixture", cases)):
        with (args.out / f"{name}.jsonl").open("x") as stream:
            for item in items:
                stream.write(json.dumps(item) + "\n")
    records.write(args.out / "bay-exposure.json", report)
    records.write(args.out / "manifest.json", {"files": records.artifacts(args.out)})
    print(json.dumps({k: v for k, v in report.items() if k != "seeds"}, indent=2))


if __name__ == "__main__":
    main()
