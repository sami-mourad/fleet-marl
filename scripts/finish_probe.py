"""At matched training starts, compare the TD target for finishing with waiting."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.world import MOVES, Task, layout, validate
from scripts import qmix_probe as probe


def starts(t, count):
    """Pick the first eligible agent per scenario by initial geometry alone."""
    free = np.argwhere(layout(t, "train") == 0)
    out = []
    for s in range(7000, 10000):
        cells = free[np.random.default_rng(s).choice(len(free), size=2 * t.agents, replace=False)]
        delta = cells[t.agents :] - cells[: t.agents]
        eligible = np.flatnonzero(np.abs(delta).sum(-1) == 1)
        if len(eligible):
            a = int(eligible[0])
            action = int(np.flatnonzero((delta[a] == MOVES).all(-1))[0])
            out.append((s, a, action))
            if len(out) == count:
                return out
    raise ValueError("insufficient eligible starts")


def pairs(t, subjects):
    keys = [(i, s, 0) for i, (s, _, _) in enumerate(subjects)]
    actions = np.zeros((len(keys), 1, t.agents), dtype=np.uint8)
    ix = np.arange(len(keys))
    agents = np.array([a for _, a, _ in subjects])
    result = []
    for finish in (False, True):
        if finish:
            actions[ix, 0, agents] = [m for _, _, m in subjects]
        rows, _ = probe.collect_batch(t, None, keys, 0, "train", recorded=actions)
        validate(t, rows, keys, "train")
        if (
            rows["blocked"].any()
            or not rows["timeout"].all()
            or rows["terminal"].any()
            or not (rows["arrived"][ix, 0, agents] == finish).all()
            or not (rows["arrived"].sum((1, 2)) == int(finish)).all()
        ):
            raise ValueError("invalid action consequence")
        result.append(rows)
    for field in ("state", "obs", "alive"):
        if not np.array_equal(result[0][field][:, 0], result[1][field][:, 0]):
            raise ValueError("unpaired histories")
    return result


@torch.no_grad()
def values(t, model, rows):
    obs = torch.from_numpy(rows["obs"].copy())
    action = torch.from_numpy(rows["action"].copy()).long()
    state = torch.from_numpy(rows["state"].copy())
    alive = torch.from_numpy(rows["alive"].copy())
    q = model.actor(obs, action)
    delayed = model.target["actor"](obs, action)
    best = q[:, 1].argmax(-1).masked_fill(~alive[:, 1], 0)
    now = q[:, 0].gather(-1, action[:, 0, :, None]).squeeze(-1)
    qtot = model.online["mixer"](state[:, 0], now, alive[:, 0])
    future = delayed[:, 1].gather(-1, best[:, :, None]).squeeze(-1)
    boot = model.target["mixer"](state[:, 1], future, alive[:, 1])
    r = probe.train_batch(t, rows, "progress")["reward"][:, 0]
    return q[:, 0].numpy(), qtot.numpy(), boot.numpy(), r


def compare(t, model, subjects, paired):
    w, f = [values(t, model, r) for r in paired]
    if not np.allclose(f[3] - w[3], (1 + 0.5 * probe.GAMMA) / 4, atol=1e-6):
        raise ValueError("unexpected one-step bonus")
    results = []
    for i, (seed, agent, action) in enumerate(subjects):
        q = w[0][i, agent]
        immediate = float(f[3][i] - w[3][i])
        bootstrap = probe.GAMMA * float(f[2][i] - w[2][i])
        results.append(
            {
                "scenario": seed,
                "agent": agent,
                "goal": action,
                "greedy": int(q.argmax()),
                "utility_gap": float(q[action] - q[0]),
                "utility_vs_best_other": float(q[action] - np.delete(q, action).max()),
                "mixed_gap": float(f[1][i] - w[1][i]),
                "reward_gap": immediate,
                "bootstrap_gap": bootstrap,
                "target_gap": immediate + bootstrap,
            }
        )
    return results


def summarize(cases):
    keys = ("utility_gap", "mixed_gap", "reward_gap", "bootstrap_gap", "target_gap")
    return {
        "n": len(cases),
        "chose_goal": sum(r["greedy"] == r["goal"] for r in cases),
        "actor_prefers_wait": sum(r["utility_gap"] < 0 for r in cases),
        "target_prefers_wait": sum(r["target_gap"] < 0 for r in cases),
        **{key: float(np.mean([r[key] for r in cases])) for key in keys},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12])
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = Task(horizon=1)
    subjects = starts(t, 256)
    paired = pairs(t, subjects)
    args.out.mkdir(parents=True, exist_ok=False)
    records.write(
        args.out / "run.json",
        {
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "seeds": args.seeds,
            "script": records.sha(Path(__file__)),
            "probe": records.sha(Path(probe.__file__)),
            "scenarios": subjects,
        },
    )
    full = {}
    with (args.out / "cases.jsonl").open("x") as stream:
        for seed in args.seeds:
            for step in (512, 1200):
                path = args.source / f"progress-{seed}-{step}"
                if not records.verify(path)["source_matches"]:
                    raise ValueError("checkpoint source mismatch")
                d = records.read(path / "training.json")
                learner = probe.make_learner(Task(), seed, "cpu", "progress")
                replay = probe.Replay(Task(), seed, 15, 4)
                probe.restore(path / "checkpoint.pt", d["plan"], learner, replay)
                if learner.steps != step or learner.digest() != d["digest"]:
                    raise ValueError("checkpoint mismatch")
                cases = compare(t, learner, subjects, paired)
                for c in cases:
                    stream.write(
                        json.dumps({"seed": seed, "step": step, **c}, allow_nan=False) + "\n"
                    )
                full[path.name] = {"learner": d["digest"], **summarize(cases)}
                print(path.name, summarize(cases), flush=True)
    records.write(args.out / "summary.json", full)
    records.write(args.out / "manifest.json", {"files": records.artifacts(args.out)})


if __name__ == "__main__":
    main()
