"""Matched route diagnosis for frozen validation policies in real POGEMA worlds."""

import argparse
import hashlib
import json
import sys
from collections import Counter, deque
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import Actor
from fleetbench.world import MOVES, GridConfig, Task, expert, layout, pogema_v0, scores, validate

TASK = Task()
BOARD = layout(TASK, "val")
SPECS = [(i, 1000 + i, 485) for i in range(20)]


def mask_peers(obs):
    """Delete other agents only, retaining the center cell and both other channels."""
    out = obs.clone()
    out[..., 25:37] = 0
    out[..., 38:50] = 0
    return out


class HiddenPeers:
    def __init__(self, actor):
        self.actor = actor

    def tick(self, obs, prev, hidden):
        return self.actor.tick(mask_peers(obs), prev, hidden)


class GoalSign:
    """Use only the visible clipped goal displacement and adjacent static walls."""

    def tick(self, obs, prev, hidden):
        index = obs[..., 50:75].argmax(-1)
        delta = torch.stack([index // 5 - 2, index % 5 - 2], -1)
        moves = torch.from_numpy(MOVES)
        utilities = (delta @ moves.T).float()
        utilities[..., 1:] -= 0.5
        walls = obs[..., [12, 7, 17, 11, 13]].bool()
        return utilities.masked_fill(walls, -10.0), torch.zeros_like(prev)


def distances(goal):
    """Static shortest paths. Used only for scoring."""
    result = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for move in MOVES[1:]:
            other = tuple(map(int, move + cell))
            if min(other) >= 0 and max(other) < 9 and not BOARD[other] and other not in result:
                result[other] = result[cell] + 1
                queue.append(other)
    return result


def classify(source, destination, action, occupied, requests):
    if action == 0:
        return "wait"
    target = tuple(map(int, source + MOVES[action]))
    if tuple(destination) == target:
        return "move"
    if tuple(destination) != tuple(source):
        raise ValueError("unexpected displacement")
    if min(target) < 0 or max(target) >= 9 or BOARD[target]:
        return "wall"
    if target in occupied:
        return "occupied"
    if requests[target] > 1:
        return "contested"
    raise ValueError("unexplained blocked action")


def route(seed, agent, goal, path, actions, events):
    d = distances(tuple(goal))
    remaining = [d[tuple(p)] for p in path]
    finished = remaining[-1] == 0
    if any(v == 0 for v in remaining[:-1]):
        raise ValueError("post-retirement decision")
    stall = events[::-1].index("move") if "move" in events else len(events)
    return {
        "scenario": seed,
        "agent": agent,
        "goal": goal,
        "path": path,
        "actions": actions,
        "events": events,
        "distances": remaining,
        "progress": remaining[0] - remaining[-1],
        "arrival": len(actions) if finished else None,
        "static_suffix": stall,
    }


def joint_routes(row):
    # Training-only state is decoded after decisions are final.
    seed = int(row["seed"])
    cells = np.rint(row["state"][:, 81:97].reshape(-1, 2, 4, 2) * 9).astype(int)
    plans = cells[:-1, 0] + MOVES[row["action"]]
    for i in range(4):
        n = int((row["valid"] & row["alive"][:-1, i]).sum())
        actions = row["action"][:n, i].tolist()
        path = cells[: n + 1, 0, i].tolist()
        events = []
        for t, action in enumerate(actions):
            live = row["alive"][t]
            occupied = set(map(tuple, cells[t, 0, live]))
            requests = Counter(map(tuple, plans[t, live]))
            events.append(classify(path[t], path[t + 1], action, occupied, requests))
        yield route(seed, i, cells[0, 1, i].tolist(), path, actions, events)


@torch.no_grad()
def isolated(reference, actor, random_tape=None):
    """Create an actual solo environment with the registered team start and goal."""
    start, goal = reference["path"][0], reference["goal"]
    cfg = GridConfig(
        map=BOARD.tolist(),
        num_agents=1,
        agents_xy=[start.copy()],
        targets_xy=[goal.copy()],
        obs_radius=2,
        seed=reference["scenario"],
        collision_system="block_both",
        on_target="finish",
        max_episode_steps=24,
    )
    env = pogema_v0(grid_config=cfg)
    try:
        obs, _ = env.reset()
        xy = (np.asarray(env.unwrapped.get_agents_xy()[0]) - 2).tolist()
        target = (np.asarray(env.unwrapped.get_targets_xy()[0]) - 2).tolist()
        if xy != start or target != goal:
            raise ValueError("solo scenario does not match the team route")
        path, actions, events = [start], [], []
        hidden, prev = None, torch.tensor([5])
        for t in range(24):
            if random_tape is not None:
                action = int(random_tape[t])
            elif actor is None:
                action = expert(BOARD, path[-1], goal)
            else:
                local = torch.zeros(1, 76)
                local[0, :-1] = torch.as_tensor(obs[0]).flatten()
                q, hidden = actor.tick(local, prev, hidden)
                action = int(q.argmax(-1).item())
                prev = torch.tensor([action])
            obs, _, done, trunc, _ = env.step([action])
            end = (np.asarray(env.unwrapped.get_agents_xy()[0]) - 2).tolist()
            events.append(classify(path[-1], end, action, set(), Counter()))
            actions.append(action)
            path.append(end)
            if done[0] or trunc[0]:
                break
        return route(reference["scenario"], reference["agent"], goal, path, actions, events)
    finally:
        env.close()


def summary(routes):
    groups = {}
    counts = Counter()
    arrivals, starts = [], []
    for r in routes:
        groups.setdefault(r["scenario"], []).append(r["arrival"] is not None)
        counts.update(r["events"])
        if r["arrival"] is not None:
            arrivals.append(r["arrival"])
            starts.append(r["distances"][0])
    return {
        "routes": len(routes),
        "decisions": counts.total(),
        "outcomes": dict(counts),
        "arrivals": len(arrivals),
        "any_arrival": sum(any(g) for g in groups.values()),
        "all_arrive": sum(all(g) for g in groups.values()),
        "median_arrival": median(arrivals) if arrivals else None,
        "shortest_arrivals": sum(a == d for a, d in zip(arrivals, starts)),
        "by_tick_4": sum(a <= 4 for a in arrivals),
        "by_tick_4_initially_near": sum(r["distances"][0] <= 4 for r in routes),
        "median_start_on_success": median(starts) if starts else None,
        "mean_progress": mean(r["progress"] for r in routes),
        "stalled_failures": sum(r["arrival"] is None and r["static_suffix"] >= 4 for r in routes),
    }


def paired(a, b):
    if len(a) != len(b):
        raise ValueError("route count mismatch")
    changes = Counter()
    for first, second in zip(a, b):
        if first["path"][0] != second["path"][0] or any(
            first[k] != second[k] for k in ("scenario", "agent", "goal")
        ):
            raise ValueError("unpaired routes")
        before, after = first["arrival"] is not None, second["arrival"] is not None
        changes[
            "both" if before and after else "lost" if before else "gained" if after else "neither"
        ] += 1
    return dict(changes)


def check_divergence(masked, solo):
    """Reject action differences until interference actually changes motion."""
    for t, action in enumerate(masked["actions"]):
        if t >= len(solo["actions"]) or action != solo["actions"][t]:
            raise ValueError("policy changed before physical interference")
        if masked["path"][t + 1] != solo["path"][t + 1]:
            if masked["events"][t] not in ("occupied", "contested") or solo["events"][t] != "move":
                raise ValueError("first motion difference is unexplained")
            return
    if len(masked["actions"]) != len(solo["actions"]):
        raise ValueError("retirement mismatch without interference")


def evaluate(name, actor, stream, specs=SPECS):
    random = name == "random"
    rows, _ = collect_batch(TASK, actor, specs, float(random), "val", teacher=actor is None)
    validate(TASK, rows, specs, "val")
    teams = [r for row in rows for r in joint_routes(row)]
    if name.startswith("qmix"):
        masked, _ = collect_batch(TASK, HiddenPeers(actor), specs, 0.0, "val")
        validate(TASK, masked, specs, "val")
        hidden = [r for row in masked for r in joint_routes(row)]
    else:
        # All three controls ignore peer observations by construction.
        hidden = teams
    routes = []
    for i, team in enumerate(teams):
        tape = None
        if random:
            eid, seed, _ = specs[i // 4]
            rng = np.random.default_rng([seed, eid, 41])
            tape = []
            for _ in range(24):
                rng.random(4)
                tape.append(rng.integers(5, size=4)[i % 4])
            if tape[: len(team["actions"])] != team["actions"]:
                raise ValueError("random stream mismatch")
        solo = isolated(team, actor, tape)
        check_divergence(hidden[i], solo)
        routes.append(solo)
        stream.write(
            json.dumps({"policy": name, "team": team, "masked": hidden[i], "isolated": solo}) + "\n"
        )
    return {
        "team": summary(teams),
        "masked": summary(hidden),
        "isolated": summary(routes),
        "mask_change": paired(teams, hidden),
        "physical_change": paired(hidden, routes),
        "total_change": paired(teams, routes),
        "scores": scores(rows),
    }


def load_actor(folder, baseline):
    current = json.loads((folder / "training.json").read_text())
    original = json.loads((baseline / "training.json").read_text())
    keys = ("digest", "state_sha256", "actor_sha256", "plan_sha256", "steps", "ticks", "validation")
    if any(current[k] != original[k] for k in keys) or current["ticks"] != 12000:
        raise ValueError("training reproduction mismatch")
    file = folder / "checkpoint-485.pt"
    manifest = json.loads(file.with_suffix(".json").read_text())
    if (
        hashlib.sha256(file.read_bytes()).hexdigest() != manifest["file_sha256"]
        or manifest["state_sha256"] != original["state_sha256"]
    ):
        raise ValueError("checkpoint mismatch")
    state = torch.load(file, map_location="cpu", weights_only=True)
    actor = Actor(TASK).eval()
    actor.load_state_dict(
        {
            k.removeprefix("actor."): v
            for k, v in state["learner"]["online"].items()
            if k.startswith("actor.")
        }
    )
    if actor_hash(actor) != original["actor_sha256"]:
        raise ValueError("actor mismatch")
    return actor, {k: original[k] for k in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trains", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    result = {}
    with (args.out / "routes.jsonl").open("x") as stream:
        for seed in (7, 8, 9):
            actor, ref = load_actor(args.trains / f"train-{seed}", args.reference / f"team-{seed}")
            name = f"qmix-{seed}"
            item = evaluate(name, actor, stream)
            if item["scores"] != ref["validation"]["greedy"]:
                raise ValueError("greedy policy mismatch")
            result[name] = dict(reference=ref, **item)
        for name, policy in (("random", GoalSign()), ("goal_sign", GoalSign()), ("bfs", None)):
            result[name] = evaluate(name, policy, stream)
    with (args.out / "diagnosis.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
