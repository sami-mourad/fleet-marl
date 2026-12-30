"""Pre-M2 QMIX learning probes. Original M1 code and validation receipts stay immutable."""

import argparse
import copy
import hashlib
import json
import os
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import online, profile, records
from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import GAMMA, Actor, Learner, state_digest
from fleetbench.world import Task, layout, scores, validate

ARMS = ("base", "fast", "slow", "scaled", "progress", "recipe")
DECAY = {"fast": 3000, "slow": 50000}


class WideActor(Actor):
    """Benchmark-inspired larger recurrent utility. Retain the original mixer."""

    def __init__(self, t):
        nn.Module.__init__(self)
        self.previous = nn.Embedding(6, 8)
        self.encoder = nn.Linear(t.features + 8, 256)
        self.cell = nn.GRUCell(256, 256)
        self.head = nn.Linear(256, 5)

    def tick(self, obs, prev, hidden=None):
        x = self._encode(obs, prev)
        h = self.cell(
            x.flatten(0, -2), None if hidden is None else hidden.flatten(0, -2)
        ).reshape_as(x)
        return self.head(h), h

    def forward(self, obs, actions):
        prev = torch.cat([torch.full_like(actions[:, :1], 5), actions], 1)
        h = None
        states = []
        for x in self._encode(obs, prev).unbind(1):
            h = self.cell(x.flatten(0, 1), h)
            states.append(h.reshape_as(x))
        return self.head(torch.stack(states, 1))


def make_learner(task, seed, device, arm):
    learner = Learner(task, seed, device)
    if arm == "recipe":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            learner.online["actor"] = WideActor(task).to(device)
        learner.target = copy.deepcopy(learner.online).eval().requires_grad_(False)
        learner.optim = torch.optim.Adam(learner.online.parameters(), lr=0.001, foreach=False)
    return learner


@lru_cache
def distances(task):
    """All-pairs obstacle-aware shortest distances on the training board only."""
    board = layout(task, "train")
    n = task.size
    cells = np.arange(n * n)
    xy = np.column_stack(np.divmod(cells, n))
    adjacent = abs(xy[:, None] - xy[None, :]).sum(-1) == 1
    free = ~board.ravel().astype(bool)
    d = np.where(adjacent & free[:, None] & free[None, :], 1, 999)
    np.fill_diagonal(d, 0)
    for i in cells:
        np.minimum(d, d[:, i, None] + d[i, None, :], out=d)
    return d


def potential(task, rows):
    """Phi is zero when the team finishes. External timeouts keep the last true value."""
    state = rows["state"][:, :, task.size**2 : -task.agents]
    coords = (
        np.rint(state * task.size)
        .astype(int)
        .reshape(len(rows), task.horizon + 1, 2, task.agents, 2)
    )
    cells = coords[..., 0] * task.size + coords[..., 1]
    d = distances(task)[cells[:, :, 0], cells[:, :, 1]]
    if np.any((d == 999) & rows["alive"]):
        raise ValueError("unreachable training goal")
    return -0.5 * (d * rows["alive"]).mean(-1)


def train_batch(task, rows, arm):
    if arm not in ("scaled", "progress"):
        return rows
    result = rows.copy()
    if arm == "scaled":
        result["reward"] *= task.agents
    else:
        phi = potential(task, rows)
        result["reward"] += (GAMMA * phi[:, 1:] - phi[:, :-1]) * rows["valid"]
    return result


def version(eid, prefill, worlds):
    return max(0, ((eid - prefill) // worlds) * worlds)


def specs(seed, first, n, prefill, worlds):
    return [
        (i, online._spec(seed, i)[1], version(i, prefill, worlds)) for i in range(first, first + n)
    ]


class Replay(online.Replay):
    def __init__(self, task, seed, prefill, worlds):
        super().__init__(task, seed)
        self.prefill, self.worlds = prefill, worlds

    def expected(self, first, n):
        return specs(self.seed, first, n, self.prefill, self.worlds)

    def append(self, row, policy):
        validate(self.task, np.array([row]), self.expected(self.count, 1), "train")
        i = self.count % len(self.rows)
        self.rows[i], self.policies[i] = row, policy
        self.count += 1
        self.ticks += int(row["valid"].sum())

    def load_state_dict(self, state):
        self.rows.view("u1")[:] = state["storage"].numpy()
        self.count, self.ticks = state["count"], state["ticks"]
        self.rng.bit_generator.state = state["rng"]
        self.policies = state["policies"]
        n = min(self.count, len(self.rows))
        first = self.count - n
        validate(
            self.task, self.read(list(range(first, self.count))), self.expected(first, n), "train"
        )

    def sample(self, batch):
        n = min(self.count, len(self.rows))
        return self.rng.choice(n, batch, replace=False) + (self.count - n)


def evaluate(task, actor, seed, steps, group, n, epsilon=0):
    split = "val" if group == "val" else "train"
    first = {"val": 1000, "fresh": 3000, "seen": None}[group]
    keys = [(i, online._spec(seed, i)[1] if first is None else first + i, steps) for i in range(n)]
    rows, _ = collect_batch(task, actor, keys, epsilon, split)
    validate(task, rows, keys, split)
    outcomes = [{"seed": int(r["seed"]), **online._outcome(r)} for r in rows]
    return {
        "n": n,
        **scores(rows),
        "any": int(rows["arrived"].any((1, 2)).sum()),
        "all": int(rows["terminal"].any(1).sum()),
        "individuals": int(rows["arrived"].sum()),
        "cases": outcomes,
    }


def save(out, plan, learner, replay):
    state = online._cpu(
        {"plan": plan, "learner": learner.state_dict(), "replay": replay.state_dict()}
    )
    tmp = out / "checkpoint.partial"
    torch.save(state, tmp)
    path = out / "checkpoint.pt"
    tmp.replace(path)
    records.write(
        out / "checkpoint.json",
        {
            "sha256": records.sha(path),
            "state": state_digest(state),
            "steps": learner.steps,
            "ticks": replay.ticks,
        },
    )


def restore(path, plan, learner, replay):
    receipt = records.read(path.with_suffix(".json"))
    if receipt["sha256"] != records.sha(path):
        raise ValueError("checkpoint digest mismatch")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["plan"] != plan or state_digest(state) != receipt["state"]:
        raise ValueError("checkpoint plan or content mismatch")
    learner.load_state_dict(state["learner"])
    replay.load_state_dict(state["replay"])
    if (
        learner.steps != receipt["steps"]
        or replay.ticks != receipt["ticks"]
        or replay.count != replay.prefill + learner.steps
        or learner.steps % replay.worlds
    ):
        raise ValueError("checkpoint boundary mismatch")


def run(a, task, device):
    out = a.out
    prefill = max(16, a.batch) - 1
    plan = {
        "schema": 1,
        "task": asdict(task),
        "arm": a.arm,
        "seed": a.seed,
        "worlds": a.worlds,
        "batch": a.batch,
        "prefill": prefill,
        "decay": DECAY.get(a.arm, 10000),
        "capacity": online.CAPACITY,
        "gamma": GAMMA,
        "target_every": online.SYNC_EVERY,
        "actor_width": 256 if a.arm == "recipe" else 32,
        "lr": 0.001 if a.arm == "recipe" else 0.0005,
        "script": records.sha(Path(__file__)),
        "source": state_digest(records.source_hashes()),
        "device": str(device),
        "torch": str(torch.__version__),
    }
    learner = make_learner(task, a.seed, device, a.arm)
    actor = copy.deepcopy(learner.actor).cpu().eval()
    replay = Replay(task, a.seed, prefill, a.worlds)
    if a.resume:
        restore(a.resume, plan, learner, replay)
    if a.steps <= learner.steps or a.steps % a.worlds:
        raise ValueError("steps must extend the checkpoint by complete waves")
    initial = learner.steps
    curve = []
    sampled = 0
    start = clock()
    with (out / "events.jsonl").open("x", encoding="utf8") as log:

        def record(**item):
            log.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")

        while learner.steps < a.steps:
            warm = replay.count < prefill
            size = 1 if warm else a.worlds
            actor.load_state_dict(learner.actor.state_dict())
            policy = actor_hash(actor)
            key = replay.expected(replay.count, size)
            eps = max(0.05, 1 - replay.ticks / plan["decay"])
            before = clock()
            rows, times = collect_batch(task, actor, key, eps)
            collection_ns = clock() - before
            record(
                kind="wave",
                first=replay.count,
                size=size,
                version=learner.steps,
                actor=policy,
                epsilon=eps,
                elapsed_ns=collection_ns,
                forward_ns=sum(times["forward_ns"]),
                env_ns=sum(times["step_ns"]),
            )
            for row in rows:
                replay.append(row, policy)
                record(
                    kind="collect",
                    episode=replay.count - 1,
                    seed=int(row["seed"]),
                    train_ticks=replay.ticks,
                    version=int(row["version"]),
                    reward_ticks=int((row["reward"] > 0).sum()),
                    **online._outcome(row),
                )
                if warm:
                    continue
                ids = replay.sample(a.batch)
                drawn = replay.read(ids)
                batch = train_batch(task, drawn, a.arm)
                before = clock()
                stats = learner.update(batch)
                sampled += stats["sampled_ticks"]
                record(
                    kind="update",
                    ids=ids.tolist(),
                    train_ticks=replay.ticks,
                    update_ns=clock() - before,
                    consumed=hashlib.sha256(batch.tobytes()).hexdigest(),
                    **stats,
                )
            log.flush()
            if not warm and learner.steps % 120 == 0:
                actor.load_state_dict(learner.actor.state_dict())
                val = evaluate(task, actor, a.seed, learner.steps, "val", 20)
                val.pop("cases")
                curve.append({"steps": learner.steps, "ticks": replay.ticks, **val})
    train_s = (clock() - start) / 1e9
    if a.save:
        save(out, plan, learner, replay)
    actor.load_state_dict(learner.actor.state_dict())
    validation = evaluate(task, actor, a.seed, learner.steps, "val", a.eval_n)
    results = {"validation": validation}
    if a.diagnose:
        results.update(
            random=evaluate(task, actor, a.seed, learner.steps, "val", a.eval_n, 1.0),
            fresh=evaluate(task, actor, a.seed, learner.steps, "fresh", a.eval_n),
            seen=evaluate(task, actor, a.seed, learner.steps, "seen", min(20, replay.count)),
        )
    result = {
        "plan": plan,
        "ticks": replay.ticks,
        "steps": learner.steps,
        "episodes": replay.count,
        "initial_step": initial,
        "sampled_ticks": sampled,
        "train_s": train_s,
        "curve": curve,
        "digest": learner.digest(),
        "actor_sha256": actor_hash(actor),
        "heldout": None,
        **results,
    }
    records.write(out / "training.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--arm", choices=ARMS, default="base")
    p.add_argument("--steps", type=int, default=485)
    p.add_argument("--device", choices=["cpu", "cuda", "tpu"], default="cpu")
    p.add_argument("--batch", type=int, choices=[8, 16, 32], default=8)
    p.add_argument("--worlds", type=int, choices=[1, 4, 8], default=1)
    p.add_argument("--eval-n", type=int, default=20)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    if not 0 <= a.seed < 2**31 or not 1 <= a.eval_n <= 200:
        p.error("invalid seed or evaluation count")
    if a.arm == "recipe" and a.batch != 32:
        p.error("recipe requires --batch 32")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    task = Task()
    a.out.mkdir(parents=True, exist_ok=False)
    start = clock()
    records.write(
        a.out / "run.json",
        {
            "command": ["python", "scripts/qmix_probe.py", *sys.argv[1:]],
            "source": records.source_hashes(),
            "machine": records.machine(),
            "versions": records.packages(),
            "script": records.sha(Path(__file__)),
            "task": asdict(task),
        },
    )
    try:
        device = profile.resolve(a.device)
        torch.use_deterministic_algorithms(device.type != "xla")
        records.write(a.out / "device.json", profile.describe(device))
        result = run(a, task, device)
    except BaseException as exc:
        records.write(a.out / "failure.json", {"error": type(exc).__name__, "detail": str(exc)})
        raise
    records.write(
        a.out / "manifest.json", {"elapsed_ns": clock() - start, "files": records.artifacts(a.out)}
    )
    print(
        a.out,
        result["steps"],
        result["ticks"],
        result["validation"]["all"],
        result["validation"]["individuals"],
    )


if __name__ == "__main__":
    main()
