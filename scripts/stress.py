"""Frozen local action filters, execution noise and six-tick recurrent replay."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleetbench.collector import collect_batch
from fleetbench.world import scores, validate
from scripts.diagnose_team import TASK, GoalSign, load_actor

SPECS = [(i, 1000 + i, 485) for i in range(100)]


def tape(specs):
    return np.stack([np.random.default_rng([s, 717]).random((24, 4)) < 0.05 for _, s, _ in specs])


def avoid_walls(q, obs):
    """The first 25 elements are the static wall patch. Wait is always feasible."""
    out = q.clone()
    walls = obs[..., [7, 17, 11, 13]].bool()
    out[..., 1:].masked_fill_(walls, torch.finfo(q.dtype).min)
    return out


class Execution:
    def __init__(self, actor, mask, noise):
        self.actor, self.mask, self.noise = actor, mask, noise
        self.previous, self.requested = [], []

    def tick(self, obs, prev, hidden):
        self.previous.append(prev.numpy().copy())
        q, h = self.actor.tick(obs, prev, hidden)
        if not torch.isfinite(q).all():
            raise ValueError("nonfinite utility")
        selected = (avoid_walls(q, obs) if self.mask else q).argmax(-1)
        noise = self.noise[:, len(self.requested)]
        self.requested.append(selected.numpy())
        # The collector feeds back the executed action, including injected waits.
        executed = selected.masked_fill(torch.from_numpy(noise), 0)
        return torch.nn.functional.one_hot(executed, 5).float(), h


def execute(actor, mask, noise, specs=SPECS):
    policy = Execution(actor, mask, noise)
    rows, _ = collect_batch(TASK, policy, specs, 0, "val")
    validate(TASK, rows, specs, split="val")
    n = len(policy.requested)
    live = rows["alive"][:, :-1] & rows["valid"][:, :, None]
    requested = np.zeros_like(rows["action"])
    requested[:, :n] = np.stack(policy.requested, axis=1)
    requested[~live] = 0
    if not np.array_equal(rows["action"], np.where(noise, 0, requested)):
        raise ValueError("execution mismatch")
    if not (policy.previous[0] == 5).all() or not np.array_equal(
        np.stack(policy.previous, axis=1)[:, 1:], rows["action"][:, : n - 1]
    ):
        raise ValueError("incorrect action history")
    return rows, requested


@torch.no_grad()
def chunk_audit(actor, rows):
    """Three passes on identical observations, including the true prior executed action."""
    obs = torch.from_numpy(rows["obs"][:, :-1].copy())
    actions = torch.from_numpy(rows["action"].copy()).long()
    prev = torch.cat([torch.full_like(actions[:, :1], 5), actions[:, :-1]], 1)
    active = torch.from_numpy((rows["alive"][:, :-1] & rows["valid"][:, :, None]).copy())

    def unroll(width, reset):
        hidden, values = None, []
        for start in range(0, TASK.horizon, width):
            if reset:
                hidden = None
            elif hidden is not None:
                hidden = hidden.clone()
            for t in range(start, start + width):
                q, hidden = actor.tick(obs[:, t], prev[:, t], hidden)
                values.append(q)
        return torch.stack(values, 1)

    base = unroll(24, False)
    if not torch.equal(base.argmax(-1)[active], actions[active]):
        raise ValueError("baseline sequence does not reproduce the executed policy")
    result = {}
    for mode in ("carry", "reset"):
        q = unroll(6, mode == "reset")
        change = q.argmax(-1) != base.argmax(-1)
        error = (q - base).abs()
        if mode == "carry" and not torch.equal(q[active], base[active]):
            raise ValueError("carried chunk changed utilities")
        result[mode] = {
            "active": int(active.sum()),
            "disagreements": int(change[active].sum()),
            "mean_abs_utility_delta": float(error[active].double().mean()),
            "max_abs_utility_delta": float(error[active].max()),
            "ticks": [
                {
                    "tick": t,
                    "active": int(active[:, t].sum()),
                    "disagreements": int((change[:, t] & active[:, t]).sum()),
                    "sum_abs_utility_delta": float(error[:, t][active[:, t]].double().sum()),
                }
                for t in range(TASK.horizon)
            ],
        }
    return result


def measure(actor, mask, noise, name, stream):
    rows, requested = execute(actor, mask, noise)
    changed = requested != rows["action"]
    active = rows["alive"][:, :-1] & rows["valid"][:, :, None]
    for i, row in enumerate(rows):
        stream.write(
            json.dumps(
                {
                    "policy": name,
                    "seed": int(row["seed"]),
                    "requested": requested[i].tolist(),
                    "executed": row["action"].tolist(),
                    "noise_slots": np.argwhere(noise[i]).tolist(),
                    "arrivals": np.argwhere(row["arrived"]).tolist(),
                    "valid_ticks": int(row["valid"].sum()),
                    "blocked": int(row["blocked"].sum()),
                    "sha256": hashlib.sha256(row.tobytes()).hexdigest(),
                },
                separators=(",", ":"),
            )
            + "\n"
        )
    return rows, {
        "arrivals": int(rows["arrived"].sum()),
        "teams": int(rows["terminal"].sum()),
        "decisions": int(active.sum()),
        "wait_events": int((active & noise).sum()),
        "actions_changed": int(changed.sum()),
        "blocked": int(rows["blocked"].sum()),
        "additional_80_arrivals": int(rows["arrived"][20:].sum()),
        "additional_80_teams": int(rows["terminal"][20:].sum()),
        "scores": scores(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trains", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=False)
    common = tape(SPECS)
    results = {
        "split": "val",
        "tape_sha256": hashlib.sha256(common.tobytes()).hexdigest(),
        "actors": {},
        "conditions": {},
        "chunks": {},
    }
    cases = [("goal_sign", GoalSign(), False)]
    for seed in (7, 8, 9):
        actor, ref = load_actor(args.trains / f"train-{seed}", args.reference / f"team-{seed}")
        results["actors"][f"qmix-{seed}"] = ref
        cases.extend([(f"qmix-{seed}", actor, False), (f"qmix-{seed}-mask", actor, True)])
    with (args.out / "episodes.jsonl").open("x") as f:
        for name, actor, mask in cases:
            for mode, noise in (("clean", np.zeros_like(common)), ("wait05", common)):
                label = f"{name}-{mode}"
                rows, result = measure(actor, mask, noise, label, f)
                results["conditions"][label] = result
                if name in results["actors"] and mode == "clean":
                    if scores(rows[:20]) != results["actors"][name]["validation"]["greedy"]:
                        raise ValueError("original scenario scores changed")
                    results["chunks"][name] = chunk_audit(actor, rows)
    with (args.out / "stress.json").open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
