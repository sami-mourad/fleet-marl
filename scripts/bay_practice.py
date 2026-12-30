"""Matched live continuations with and without exposure to analogous passing bays."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fleetbench import records
from fleetbench.learner import GAMMA
from fleetbench.world import layout, validate
from scripts import ablate, bay_train, collapse, conflicts
from scripts import bay_policy as bp
from scripts import qmix_probe as p
from scripts.retirement import ResidualMixer

ARMS = ("plain", "attention", "radio", "both")
BRANCHES = ("longer", "practice")
END = 2912
T = bp.TASK
SHELF = layout(T, "train").ravel()


@lru_cache(maxsize=32)
def room(index):
    """A shifted, extended aisle, with varied approaches and helper locations."""
    if not 0 <= index < 24:
        raise ValueError("bad practice ID")
    pattern, orient = divmod(index, 8)

    def rotate(r, c):
        if orient >= 4:
            c = 8 - c
        for _ in range(orient % 4):
            r, c = c, 8 - r
        return r, c

    def aisle(c):
        return rotate(2, c)

    # Both ends of the aisle remain the passing agents' goals. A spur beyond
    # the far goal distinguishes this board from the ten-cell evaluation boards.
    pocket = rotate(1, 3)
    starts, goals = (
        ((3, 5, 1, 6), (8, 0, 2, 7)),
        ((3, 5, 2, 7), (8, 0, 1, 6)),
        ((3, 4, 2, 6), (8, 0, 1, 7)),
    )[pattern]
    return conflicts.Case(
        f"practice-{index}",
        "practice",
        frozenset([pocket, rotate(3, 8), *map(aisle, range(9))]),
        tuple(map(aisle, starts)),
        tuple(map(aisle, goals)),
        aisle(3),
        pocket,
        (),
    )


def template(seed):
    return room(int(np.random.default_rng([seed, 92]).integers(24)))


def mixed_batch(raw, radio):
    shelf = (raw["state"][:, 0, :81] == SHELF).all(-1)
    if shelf.all():
        return bp.augment(raw, radio)
    # Original training-board function and equivalent obstacle distances on the trees.
    batch = raw.copy()
    if shelf.any():
        batch[shelf] = p.train_batch(T, raw[shelf], "progress")
    new = raw[~shelf]
    xy = np.rint(new["state"][..., 81:97] * 9).astype(int).reshape(len(new), 25, 2, 4, 2)
    d = np.abs(xy[:, :, 0] - xy[:, :, 1]).sum(-1)
    phi = -0.5 * (new["alive"] * d).mean(-1)
    batch["reward"][~shelf] += (GAMMA * phi[:, 1:] - phi[:, :-1]) * new["valid"]
    if radio:
        batch["obs"][..., -1] = bp.messages(raw)
    return batch


class PracticeMixer(ResidualMixer):
    """All admitted states have either the shelf geometry or a certified practice tree."""

    def prior(self, state, alive):
        xy = torch.round(state[..., 81:97].reshape(*alive.shape[:-1], 2, 4, 2) * 9).long()
        flat = xy[..., 0] * 9 + xy[..., 1]
        d = self.distance[flat[..., 0, :], flat[..., 1, :]]
        shelf = (state[..., :81] == self.board).all(-1, keepdim=True)
        d = torch.where(shelf, d, (xy[..., 0, :, :] - xy[..., 1, :, :]).abs().sum(-1).float())
        return ((0.5 * d + GAMMA ** (d - 1)) * alive).mean(-1)


def extend_mixer(model):
    # Keep the actual Parameter objects bound to the restored Adam state.
    for network in (model.online, model.target):
        old = network["mixer"]
        network["mixer"] = PracticeMixer(T, old.model, old.variant).train(old.training)


def admit(pool, row, policy, case):
    if case is None:
        pool.append(row, policy)
        return
    validate(T, np.array([row]), pool.expected(pool.count, 1))
    free = frozenset(map(tuple, np.argwhere(row["state"][0, :81].reshape(9, 9) == 0)))
    xy = np.rint(9 * row["state"][0, 81:97]).astype(int).reshape(8, 2)
    if (
        case != template(int(row["seed"]))
        or free != case.free
        or not np.array_equal(xy, case.starts + case.goals)
    ):
        raise ValueError("uncertified practice episode")
    slot = pool.count % len(pool.rows)
    pool.rows[slot], pool.policies[slot] = row, policy
    pool.count += 1
    pool.ticks += int(row["valid"].sum())


def hashes():
    return {**bay_train.hashes(), "bay_practice.py": records.sha(Path(__file__))}


def fit(root, arm, seed, branch):
    parent = root / "shelves" / f"{arm}-{seed}"
    folder = root / branch / parent.name
    if not records.verify(parent)["source_matches"]:
        raise ValueError("source changed")
    source = records.read(parent / "training.json")
    if records.read(parent / "run.json")["scripts"] != bay_train.hashes():
        raise ValueError("parent training scripts changed")
    plan = bay_train.config(arm, seed)
    model = bp.learner(arm, seed)
    pool = p.Replay(T, seed, 15, 4)
    p.restore(parent / "checkpoint.pt", plan, model, pool)
    initial = model.digest()
    last = source["snapshots"]["2400"]
    if model.steps != 2400 or initial != last["digest"] or pool.ticks < 10000:
        raise ValueError("wrong fork")
    actor = bp.actor_for(arm, seed).eval()
    extend_mixer(model)
    if model.digest() != initial:
        raise ValueError("parameters or optimizer changed")
    plan = {**plan, "branch": branch, "start": 2400, "updates": END}
    folder.mkdir(parents=True, exist_ok=False)
    records.write(
        folder / "run.json",
        {
            "plan": plan,
            "source": records.source_hashes(),
            "scripts": hashes(),
            "initial": initial,
            "parent": records.sha(parent / "manifest.json"),
            "plan_sha256": records.sha(ROOT / "docs/bay-practice-plan.md"),
            "versions": records.packages(),
            "machine": records.machine(),
        },
    )
    radio = plan["heading"]
    bits = last["bits"]
    n_custom = 0
    started = perf_counter()
    with (folder / "updates.jsonl").open("x") as log:
        while model.steps < END:
            actor.load_state_dict(model.actor.state_dict())
            policy = p.actor_hash(actor)
            specs = pool.expected(pool.count, 4)
            world = [None] * 4
            if branch == "practice":
                world[2:] = [template(s[1]) for s in specs[2:]]
            batch = bp.collect(actor, specs, 0.05, radio, cases=world)
            for row, case in zip(batch, world, strict=True):
                admit(pool, row, policy, case)
                bits += bp.payload(row.reshape(1)) if radio else 0
                n_custom += int(case is not None)
                ids = pool.sample(16)
                raw = pool.read(ids)
                data = mixed_batch(raw, radio)
                collapse.line(
                    log,
                    {
                        "ids": ids.tolist(),
                        "scenario": int(row["seed"]),
                        "case": case.id if case else None,
                        "completed": bool(row["terminal"].any()),
                        "arrivals": int(row["arrived"].sum()),
                        "pair_blocks": int(row["blocked"][:, :2].sum()),
                        "raw": ablate.sha(raw),
                        "consumed": ablate.sha(data),
                        "train_ticks": pool.ticks,
                        "policy": policy,
                        "bits": bits,
                        "epsilon": 0.05,
                        **model.update(data),
                    },
                )
    actor.load_state_dict(model.actor.state_dict())
    torch.save(actor.state_dict(), folder / f"actor-{END}.pt")
    records.write(
        folder / "training.json",
        {
            "plan": plan,
            "practice_episodes": n_custom,
            "seconds": perf_counter() - started,
            "snapshots": {
                END: {
                    "actor": p.actor_hash(actor),
                    "digest": model.digest(),
                    "ticks": pool.ticks,
                    "bits": bits,
                }
            },
        },
    )
    records.write(folder / "manifest.json", {"files": records.artifacts(folder)})
    print(branch, arm, seed, n_custom, pool.ticks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--seeds", type=int, choices=bay_train.SEEDS, nargs="+", default=list(bay_train.SEEDS)
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn"), initializer=ablate.init
    ) as executor:
        jobs = [
            executor.submit(fit, args.root, a, s, b)
            for s in args.seeds
            for a in ARMS
            for b in BRANCHES
        ]
        for job in jobs:
            job.result()
