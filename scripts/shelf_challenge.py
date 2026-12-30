"""Select and certify ordinary validation shelf assignments before loading any policy."""

import argparse
import json
import sys
from collections import Counter, deque
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench.collector import collect_batch
from fleetbench.world import MOVES, Task, layout, validate

TASK = Task()
FAMILIES = ("delay", "detour")
SEEDS = range(6000, 10000)
FREE = tuple(map(int, np.flatnonzero(layout(TASK, "val") == 0)))


def _adjacent(cell):
    row, col = divmod(cell, 9)
    for action, (dr, dc) in enumerate(MOVES):
        r, c = int(row + dr), int(col + dc)
        if 0 <= r < 9 and 0 <= c < 9 and r * 9 + c in FREE:
            yield r * 9 + c, action


ARCS = {cell: dict(_adjacent(cell)) for cell in FREE}


def _distances(goal):
    distance = {goal: 0}
    pending = deque([goal])
    while pending:
        source = pending.popleft()
        for target in ARCS[source]:
            if target not in distance:
                distance[target] = distance[source] + 1
                pending.append(target)
    return distance


DIST = {goal: _distances(goal) for goal in FREE}


def assignment(seed):
    """Mirror world.scenario's row-major free-cell draw and verify in the simulator."""
    rng = np.random.default_rng(seed)
    cells = tuple(FREE[i] for i in rng.choice(len(FREE), size=8, replace=False))
    return cells[:4], cells[4:]


def pair_search(starts, goals, pair, waits):
    """Reachability among all static shortest-path edges, optionally with waits.

    A pair agent disappears upon reaching its own goal. Removing the other two
    agents relaxes the problem. A blocked move is already represented by waiting.
    """
    initial = tuple(starts[i] for i in pair)
    pending = deque([initial])
    seen = {initial}
    while pending:
        pos = pending.popleft()
        if pos == (None, None):
            return True, len(seen)
        options = []
        for cell, i in zip(pos, pair, strict=True):
            if cell is None:
                options.append([None])
                continue
            d = DIST[goals[i]]
            moves = [n for n in ARCS[cell] if n not in pos and d[n] < d[cell]]
            if waits:
                moves.append(cell)
            options.append(moves)
        for dest in product(*options):
            if dest[0] == dest[1]:
                continue
            nxt = tuple(None if c == goals[i] else c for c, i in zip(dest, pair, strict=True))
            if nxt not in seen:
                seen.add(nxt)
                pending.append(nxt)
    return False, len(seen)


def certificate(starts, goals):
    """First lexicographic impossible pair, preferring a stronger detour certificate."""
    delay = None
    for pair in combinations(range(4), 2):
        possible, strict = pair_search(starts, goals, pair, False)
        if possible:
            continue
        possible, relaxed = pair_search(starts, goals, pair, True)
        proof = {
            "pair": list(pair),
            "strict_states": strict,
            "waiting_states": relaxed,
            "without_delay": False,
            "with_waits_only": possible,
        }
        if not possible:
            return {"family": "detour", **proof}
        if delay is None:
            delay = {"family": "delay", **proof}
    return delay


def _plan(start, goal, reserved, detours):
    """Time-expanded search against paths of higher-priority agents."""
    d = DIST[goal]
    frontier = {start: ()}
    for t, (occupied, requested) in enumerate(reserved):
        next_states = {}
        for cell, path in frontier.items():
            # block_both forbids following another mover into its old cell.
            if cell in requested or cell in occupied:
                continue
            for dest in sorted(ARCS[cell], key=d.get):
                if dest in requested or dest in occupied or dest in next_states:
                    continue
                if not detours and d[dest] > d[cell]:
                    continue
                if d[dest] > TASK.horizon - 1 - t:
                    continue
                candidate = path + (dest,)
                if dest == goal:
                    return candidate
                next_states[dest] = candidate
        frontier = next_states
        if not frontier:
            break
    return None


def witness(starts, goals, detours):
    """Sufficient feasibility test only. Failure to find a schedule rejects the seed."""
    for priority in permutations(range(4)):
        reserved = [(set(), set()) for _ in range(TASK.horizon)]
        actions = np.zeros((TASK.horizon, 4), dtype=int)
        arrival = [0] * 4
        for i in priority:
            pos = starts[i]
            path = _plan(pos, goals[i], reserved, detours)
            if path is None:
                break
            arrival[i] = len(path)
            for t, nxt in enumerate(path):
                reserved[t][0].add(pos)
                reserved[t][1].add(nxt)
                actions[t, i] = ARCS[pos][nxt]
                pos = nxt
        else:
            return {"witness": actions[: max(arrival)].tolist(), "arrival_ticks": arrival}
    return None


def _keys(cases):
    if not cases or len({c["seed"] for c in cases}) != len(cases):
        raise ValueError("expected unique shelf challenge seeds")
    keys = []
    for i, c in enumerate(cases):
        if c["seed"] not in SEEDS:
            raise ValueError("outside registered validation range")
        starts, goals = assignment(c["seed"])
        proof = certificate(starts, goals)
        if proof is None or any(c.get(k) != v for k, v in proof.items()):
            raise ValueError("unverified pair certificate")
        if c["individual_minima"] != [DIST[g][s] for s, g in zip(starts, goals, strict=True)]:
            raise ValueError("invalid individual minima")
        keys.append((i, c["seed"], 0))
    return keys


def _outcome(row, c):
    n = int(row["valid"].sum())
    cells = np.rint(row["state"][: n + 1, 81:97].reshape(-1, 2, 4, 2) * 9).astype(int)
    index = cells[..., 0] * 9 + cells[..., 1]
    starts, goals = assignment(c["seed"])
    if tuple(index[0, 0]) != starts or tuple(index[0, 1]) != goals:
        raise ValueError("POGEMA start or goal mismatch")
    d = np.array([[DIST[goals[i]][p] for i, p in enumerate(xy)] for xy in index[:, 0]])
    increases = np.diff(d, axis=0) > 0
    pair = c["pair"]
    arrivals = row["arrived"].any(0)
    pair_count = int(arrivals[pair].sum())
    active = row["alive"][:n]
    waits = active & (row["action"][:n] == 0)
    cost = active.sum(0)
    return {
        "id": f"{c['family']}-{c['seed']}",
        "family": c["family"],
        "seed": c["seed"],
        "pair": pair,
        "pair_success": pair_count == 2,
        "team_success": bool(arrivals.all()),
        "individual_arrivals": int(arrivals.sum()),
        "pair_arrivals": pair_count,
        "blocked": int(row["blocked"].sum()),
        "waits": int(waits.sum()),
        "pair_blocked": int(row["blocked"][:, pair].sum()),
        "pair_waits": int(waits[:, pair].sum()),
        "pair_detour": bool(increases[:, pair].any()),
        "distance_increases": int(increases.sum()),
        "pair_extra_ticks": int(cost[pair].sum() - sum(c["individual_minima"][i] for i in pair)),
        "capped_cost": int(cost.sum()),
        "arrival_ticks": [
            int(t) if arrived else None for arrived, t in zip(arrivals, cost, strict=True)
        ],
        "actions": row["action"][:n].tolist(),
        "positions": cells[:, 0].tolist(),
    }


def _report(rows, cases):
    from scripts.conflicts import _summary

    results = [_outcome(row, c) for row, c in zip(rows, cases, strict=True)]
    groups = {f: [r for r in results if r["family"] == f] for f in FAMILIES}
    return {
        "summary": _summary(results),
        "by_family": {k: _summary(v) for k, v in groups.items() if v},
        "cases": results,
    }


def verify(cases):
    """Replay every schedule in the same four-agent environment, including retirement."""
    keys = _keys(cases)
    tapes = np.zeros((len(cases), 24, 4), dtype=int)
    for i, c in enumerate(cases):
        tape = np.asarray(c["witness"])
        if (
            not 1 <= len(tape) <= 24
            or tape.shape != (len(tape), 4)
            or tape.dtype.kind not in "iu"
            or (tape < 0).any()
            or (tape > 4).any()
        ):
            raise ValueError("invalid witness")
        tapes[i, : len(tape)] = tape
    rows, _ = collect_batch(TASK, None, keys, 0, "val", recorded=tapes)
    validate(TASK, rows, keys, "val")
    report = _report(rows, cases)
    for r, c in zip(report["cases"], cases, strict=True):
        if (
            not r["team_success"]
            or r["blocked"]
            or r["actions"] != c["witness"]
            or r["arrival_ticks"] != c["arrival_ticks"]
            or r["pair_extra_ticks"] <= 0
            or (r["family"] == "delay" and r["distance_increases"])
            or (r["family"] == "detour" and not r["pair_detour"])
        ):
            raise ValueError("witness failed four-agent replay")
    return report


def generate(n=32):
    """First n verified schedules per category, without consulting any model."""
    if type(n) is not int or not 1 <= n <= 32:
        raise ValueError("expected 1 to 32 cases per family")
    counts = Counter()
    cases = []
    for seed in SEEDS:
        starts, goals = assignment(seed)
        proof = certificate(starts, goals)
        if not proof or counts[proof["family"]] >= n:
            continue
        solution = witness(starts, goals, proof["family"] == "detour")
        if solution is None:
            continue
        minima = [DIST[g][s] for s, g in zip(starts, goals, strict=True)]
        cases.append({"seed": seed, "individual_minima": minima, **proof, **solution})
        counts[proof["family"]] += 1
        if len(cases) == 2 * n:
            verify(cases)
            return cases
    raise RuntimeError(f"validation range exhausted with counts {counts}")


def evaluate(actor, cases):
    """Greedy local collection. No witness commands or route distances enter the actor."""
    keys = _keys(cases)
    rows, _ = collect_batch(TASK, actor, keys, 0, "val")
    validate(TASK, rows, keys, "val")
    return _report(rows, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selected = generate()
    if args.actor:
        from scripts.deploy import load_actor

        print(json.dumps(evaluate(load_actor(args.actor), selected), indent=2, allow_nan=False))
    else:
        print(json.dumps(selected, indent=2, allow_nan=False))
