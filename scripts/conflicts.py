"""Frozen, local-observation POGEMA conflict fixtures and separate feasibility tapes."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench.world import MOVES, GridConfig, Task, pogema_v0

TASK = Task()
FAMILIES = ("crossing", "pocket")
Point = tuple[int, int]


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    free: frozenset[Point]
    starts: tuple[Point, ...]
    goals: tuple[Point, ...]
    junction: Point
    pocket: Point | None
    witness: tuple[tuple[int, ...], ...]


def _case(family, rotation, reflected):
    def point(xy):
        r, c = xy
        if reflected:
            c = 8 - c
        for _ in range(rotation):
            r, c = c, 8 - r
        return r, c

    if family == "pocket":
        # The opposite goals are the two endpoints. There is no refuge past either one.
        free = {(4, c) for c in range(9)} | {(3, 3)}
        starts = ((4, 3), (4, 5), (4, 2), (4, 6))
        goals = ((4, 8), (4, 0), (4, 1), (4, 7))
        junction, pocket = (4, 3), (3, 3)
        paths = ("U..DRRRRR", "LLLLL", "L", "R")
    else:
        free = {(4, c) for c in range(1, 8)} | {(r, 4) for r in range(1, 7)}
        starts = ((4, 3), (3, 4), (4, 2), (2, 4))
        goals = ((4, 7), (6, 4), (4, 1), (1, 4))
        junction, pocket = (4, 4), None
        paths = ("RRRR", "..DDD", "L", "U")

    actions = {
        letter: MOVES.tolist().index(list(np.subtract(point(move), point((0, 0)))))
        for letter, move in zip(".UDLR", MOVES, strict=True)
    }
    tape = tuple(
        tuple(actions[path[t]] if t < len(path) else 0 for path in paths)
        for t in range(max(map(len, paths)))
    )
    return Case(
        f"{family}-{'mirror-' if reflected else ''}r{90 * rotation}",
        family,
        frozenset(map(point, free)),
        tuple(map(point, starts)),
        tuple(map(point, goals)),
        point(junction),
        point(pocket) if pocket else None,
        tape,
    )


def fixtures():
    return tuple(
        _case(family, rotation, mirror)
        for family in FAMILIES
        for mirror in (False, True)
        for rotation in range(4)
    )


def _environment(case):
    board = np.ones((TASK.size, TASK.size), dtype=int)
    for cell in case.free:
        board[cell] = 0
    cfg = GridConfig(
        map=board.tolist(),
        num_agents=TASK.agents,
        agents_xy=list(map(list, case.starts)),
        targets_xy=list(map(list, case.goals)),
        obs_radius=TASK.radius,
        seed=42,
        collision_system="block_both",
        on_target="finish",
        max_episode_steps=TASK.horizon,
    )
    if not np.array_equal(cfg.MOVES, MOVES):
        raise ValueError("action numbering changed")
    return pogema_v0(grid_config=cfg)


def _position(env):
    return (np.asarray(env.unwrapped.get_agents_xy()) - TASK.radius).tolist()


@torch.inference_mode()
def _rollout(case, *, actor=None, tape=None):
    if (actor is None) == (tape is None):
        raise ValueError("choose either a local actor or a replay tape")
    env = _environment(case)
    try:
        obs, _ = env.reset()
        positions = [_position(env)]
        if positions[0] != list(map(list, case.starts)):
            raise ValueError("unexpected starting positions")
        prev = torch.full((1, 4), 5, dtype=torch.long)
        hidden = None
        arrivals = [None] * 4
        actions = []
        live = np.ones(4, dtype=bool)
        for t in range(TASK.horizon):
            if actor is not None:
                # The only actor inputs are three 5x5 local channels, silence, and history.
                local = torch.zeros(1, 4, 76)
                local[0, :, :75] = torch.as_tensor(np.asarray(obs), dtype=torch.float32).reshape(
                    4, 75
                )
                q, hidden = actor.tick(local, prev, hidden)
                if q.shape != (1, 4, 5) or not q.isfinite().all() or not hidden.isfinite().all():
                    raise ValueError("invalid actor output")
                command = q[0].argmax(-1).cpu().numpy()
                command[~live] = 0
            else:
                if t >= len(tape):
                    raise ValueError("incomplete tape")
                command = np.asarray(tape[t])
                if (
                    command.shape != (4,)
                    or command.dtype.kind not in "iu"
                    or (command < 0).any()
                    or (command > 4).any()
                    or command[~live].any()
                ):
                    raise ValueError("invalid tape action")
            actions.append(command.tolist())
            obs, _, done, truncated, _ = env.step(command.tolist())
            prev = torch.tensor([actions[-1]], dtype=torch.long)
            positions.append(_position(env))
            for i in np.flatnonzero(live & np.asarray(done)):
                arrivals[i] = t + 1
                live[i] = False
            if not live.any() or all(truncated):
                break
        if tape is not None and len(tape) != len(actions):
            raise ValueError("trailing actions after termination")
    finally:
        env.close()
    return _outcome(case, positions, actions, arrivals)


def _outcome(case, positions, actions, arrivals):
    # Both layouts are axis-aligned trees whose graph distances to goals equal L1.
    goals = np.asarray(case.goals)
    distance = np.abs(np.asarray(positions) - goals).sum(-1)
    gains = -np.diff(distance, axis=0)
    costs = np.array([t if t is not None else TASK.horizon for t in arrivals])
    active = np.arange(len(actions))[:, None] < costs
    moved = (np.diff(positions, axis=0) != 0).any(-1)
    waits = (np.asarray(actions) == 0) & active
    blocked = ~moved & active & ~waits
    pair_arrivals = sum(t is not None for t in arrivals[:2])
    count = sum(t is not None for t in arrivals)
    pair_detour = bool((gains[:, :2] < 0).any())
    visits = [
        next((t for t, xy in enumerate(positions) if tuple(xy[i]) == case.junction), None)
        for i in (0, 1)
    ]
    return {
        "id": case.id,
        "family": case.family,
        "pair_success": pair_arrivals == 2,
        "team_success": count == 4,
        "individual_arrivals": count,
        "pair_arrivals": pair_arrivals,
        "blocked": int(blocked.sum()),
        "waits": int(waits.sum()),
        "pair_detour": pair_detour,
        "pair_blocked": int(blocked[:, :2].sum()),
        "pair_waits": int(waits[:, :2].sum()),
        "pair_junction_ticks": visits,
        "pocket_used": any(tuple(p) == case.pocket for xy in positions for p in xy[:2]),
        "pair_extra_ticks": int((costs[:2] - distance[0, :2]).sum()),
        "capped_cost": int(costs.sum()),
        "arrival_ticks": arrivals,
        "actions": actions,
        "positions": positions,
    }


def replay(case, actions):
    """Replay explicit joint commands against the same POGEMA collision implementation."""
    return _rollout(case, tape=actions)


def _summary(rows):
    return {
        "n": len(rows),
        "pair_successes": sum(r["pair_success"] for r in rows),
        "team_successes": sum(r["team_success"] for r in rows),
        "individual_arrivals": sum(r["individual_arrivals"] for r in rows),
        "pair_arrivals": sum(r["pair_arrivals"] for r in rows),
        "blocked": sum(r["blocked"] for r in rows),
        "waits": sum(r["waits"] for r in rows),
        "pair_detours": sum(r["pair_detour"] for r in rows),
        "mean_capped_cost": sum(r["capped_cost"] for r in rows) / len(rows),
    }


def _report(rows):
    return {
        "summary": _summary(rows),
        "by_family": {f: _summary([r for r in rows if r["family"] == f]) for f in FAMILIES},
        "cases": rows,
    }


def evaluate(actor):
    """Evaluate one frozen CPU actor. No witness actions enter this code path."""
    return _report([_rollout(case, actor=actor) for case in fixtures()])


def witnesses():
    """Privileged schedules certify joint feasibility separately from policy evaluation."""
    rows = [replay(case, case.witness) for case in fixtures()]
    if any(not row["team_success"] or row["blocked"] for row in rows):
        raise ValueError("invalid feasibility witness")
    return _report(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, help="Trusted training receipt with a frozen actor")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.actor is None:
        result = {"kind": "feasibility tapes", **witnesses()}
    else:
        from scripts.deploy import load_actor

        result = {"kind": "actor", **evaluate(load_actor(args.actor))}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
