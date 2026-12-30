"""Single-writer online QMIX, drained restart and paired scenario evaluation."""

import copy
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .collector import actor_hash, collect_batch
from .learner import GAMMA, LR, MAX_NORM, SYNC_EVERY, WIDTH, Learner, state_digest
from .world import Task, collect, scores, validate

CAPACITY = 256
WARMUP = 16
BATCH = 8
EVAL_INTERVAL = 30
EVAL_SEEDS = {"val": 1000, "test": 2000}
N_EVAL = 20
DECAY_TICKS = 10_000


def _spec(seed, episode):
    # No dependence on transport order or the number of evaluation calls.
    rng = np.random.default_rng([seed, episode, 7])
    scenario_seed = int(rng.integers(10_000, 2**31))
    return episode, scenario_seed, max(0, episode + 1 - WARMUP)


def _plan(task, seed):
    return {
        "schema": 1,
        "task": asdict(task),
        "seed": seed,
        "split": "train",
        "stream": 0,
        "warmup": WARMUP,
        "capacity": CAPACITY,
        "batch": BATCH,
        "width": WIDTH,
        "sync_every": SYNC_EVERY,
        "gamma": GAMMA,
        "lr": LR,
        "clip": MAX_NORM,
        "decay_ticks": DECAY_TICKS,
        "minimum_epsilon": 0.05,
        "sampling": "PCG64(seed,17), without replacement per batch",
        "scenarios": "PCG64(seed,episode,7), integers [10000,2**31)",
        "exploration": "PCG64(scenario_seed,episode,41)",
    }


class Replay:
    """A slot can be read only with the logical episode ID owning it now."""

    def __init__(self, task, seed, capacity=CAPACITY):
        self.task, self.seed = task, seed
        self.rows = np.zeros(capacity, dtype=task.dtype())
        self.policies = [""] * capacity
        self.count = self.ticks = 0
        self.rng = np.random.default_rng([seed, 17])

    def append(self, row, policy):
        validate(self.task, np.array([row]), [_spec(self.seed, self.count)], split="train")
        slot = self.count % len(self.rows)
        self.rows[slot], self.policies[slot] = row, policy
        self.count += 1
        self.ticks += int(row["valid"].sum())

    def read(self, ids):
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or (ids < max(0, self.count - len(self.rows))).any()
            or (ids >= self.count).any()
        ):
            raise ValueError("stale or unavailable replay generation")
        rows = self.rows[ids % len(self.rows)]
        if not np.array_equal(rows["episode"], ids):
            raise ValueError("replay slot owner mismatch")
        return rows

    def draw(self):
        n = min(self.count, len(self.rows))
        return self.rng.choice(n, BATCH, replace=False) + (self.count - n)

    def state_dict(self):
        return {
            "count": self.count,
            "ticks": self.ticks,
            "policies": self.policies,
            "rng": self.rng.bit_generator.state,
            "storage": torch.from_numpy(self.rows.view("u1")),
        }

    def load_state_dict(self, state):
        self.rows.view("u1")[:] = state["storage"].numpy()
        self.count, self.ticks = state["count"], state["ticks"]
        self.rng.bit_generator.state = state["rng"]
        self.policies = state["policies"]
        ids = range(max(0, self.count - len(self.rows)), self.count)
        validate(self.task, self.read(list(ids)), [_spec(self.seed, i) for i in ids], split="train")


def _state(learner, replay, plan):
    return {
        "plan": plan,
        "learner": learner.state_dict(),
        "replay": replay.state_dict(),
        "pending": 0,
        "scheduler": "one complete episode per update after warmup",
    }


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu(v) for v in value]
    return value


def _write_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def _save(path, learner, replay, plan):
    state = _cpu(_state(learner, replay, plan))
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        torch.save(state, f)
    temp.replace(path)
    # The manifest is the commit record. A file left without it cannot be resumed.
    _write_json(
        path.with_suffix(".json"),
        {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "state_sha256": state_digest(state),
            "plan_sha256": state_digest(plan),
            "policy_sha256": actor_hash(copy.deepcopy(learner.actor).cpu()),
            "accepted": learner.steps,
            "pending": 0,
            "next_episode": replay.count,
            "next_spec": _spec(replay.seed, replay.count),
            "ticks": replay.ticks,
        },
    )


def _resume(path, learner, replay, plan):
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["file_sha256"]:
            raise ValueError("checkpoint digest mismatch")
        f.seek(0)
        state = torch.load(f, weights_only=True, map_location="cpu")
    if state["plan"] != plan or manifest["plan_sha256"] != state_digest(plan):
        raise ValueError("checkpoint plan mismatch")
    if (
        state_digest(state) != manifest["state_sha256"]
        or state["pending"] != 0
        or manifest["pending"] != 0
    ):
        raise ValueError("uncommitted or inconsistent checkpoint")
    learner.load_state_dict(state["learner"])
    replay.load_state_dict(state["replay"])
    if (
        replay.count != learner.steps + WARMUP - 1
        or replay.count != manifest["next_episode"]
        or replay.ticks != manifest["ticks"]
        or learner.steps != manifest["accepted"]
        or list(_spec(replay.seed, replay.count)) != manifest["next_spec"]
        or actor_hash(copy.deepcopy(learner.actor).cpu()) != manifest["policy_sha256"]
    ):
        raise ValueError("checkpoint cursor mismatch")


def _outcome(row):
    length = int(row["valid"].sum())
    live = row["alive"][:length]
    arrived = np.flatnonzero(row["arrived"][:length].any(axis=-1))
    return {
        "ticks": length,
        "csr": int(row["terminal"].any()),
        "arrivals": int(row["arrived"].sum()),
        "decisions": int(live.sum()),
        "blocked": int(row["blocked"].sum()),
        "timeout": int(row["timeout"].any()),
        "first_arrival": int(arrived[0] + 1) if len(arrived) else None,
    }


def _evaluate(task, actor, split, writer, learner, replay, elapsed_ns, include_random):
    actor_id = actor_hash(actor)
    result = {}
    for name, epsilon in [("greedy", 0.0), ("random", 1.0)]:
        if name == "random" and not include_random:
            continue
        specs = [(i, EVAL_SEEDS[split] + i, learner.steps) for i in range(N_EVAL)]
        rows, _ = collect_batch(task, actor, specs, epsilon, split)
        validate(task, rows, specs, split=split)
        for row in rows:
            writer.writerow(
                dict(
                    step=learner.steps,
                    train_ticks=replay.ticks,
                    elapsed_ns=elapsed_ns,
                    split=split,
                    seed=int(row["seed"]),
                    policy=name,
                    actor_sha256=actor_id,
                    **_outcome(row),
                )
            )
        result[name] = scores(rows)
    return result


def run(
    out: Path,
    task: Task,
    seed: int,
    updates: int,
    device="cpu",
    resume=None,
    checkpoint_at=37,
    heldout=False,
    tick_budget=None,
):
    """Run to an absolute update cap or the first complete episode reaching a tick cap."""
    if updates < 1 or seed < 0:
        raise ValueError("use positive updates and a nonnegative seed")
    if tick_budget is not None and tick_budget < WARMUP * task.horizon:
        raise ValueError("tick budget must accommodate the complete replay warmup")
    out = Path(out)
    plan = _plan(task, seed)
    learner = Learner(task, seed, device)
    replay = Replay(task, seed)
    if resume is not None:
        _resume(Path(resume), learner, replay, plan)
    if updates <= learner.steps or (tick_budget is not None and replay.ticks >= tick_budget):
        raise ValueError("checkpoint already reached requested budget")
    initial_step, initial_ticks = learner.steps, replay.ticks
    actor = copy.deepcopy(learner.actor).cpu().eval()
    checkpoint = None
    started = perf_counter_ns()
    sampled_ticks = 0
    eval_fields = [
        "step",
        "train_ticks",
        "elapsed_ns",
        "split",
        "seed",
        "policy",
        "actor_sha256",
        "ticks",
        "csr",
        "arrivals",
        "decisions",
        "blocked",
        "timeout",
        "first_arrival",
    ]
    with (
        out.joinpath("events.jsonl").open("x", encoding="utf8") as log,
        out.joinpath("evaluations.csv").open("x", newline="", encoding="utf8") as csvfile,
    ):
        writer = csv.DictWriter(csvfile, fieldnames=eval_fields)
        writer.writeheader()

        def record(event):
            event["elapsed_ns"] = perf_counter_ns() - started
            log.write(json.dumps(event, allow_nan=False) + "\n")

        def evaluate(split, include_random):
            actor.load_state_dict(learner.actor.state_dict())
            summary = _evaluate(
                task,
                actor,
                split,
                writer,
                learner,
                replay,
                perf_counter_ns() - started,
                include_random,
            )
            csvfile.flush()
            return summary

        baseline = evaluate("val", True)
        while learner.steps < updates:
            start = perf_counter_ns()
            actor.load_state_dict(learner.actor.state_dict())
            policy = actor_hash(actor)
            spec = _spec(seed, replay.count)
            epsilon = max(plan["minimum_epsilon"], 1 - replay.ticks / DECAY_TICKS)
            row, times = collect(task, actor, spec, "qmix", epsilon, "train")
            replay.append(row, policy)
            record(
                dict(
                    kind="collect",
                    episode=spec[0],
                    seed=spec[1],
                    version=spec[2],
                    generation=spec[0] // CAPACITY,
                    epsilon=epsilon,
                    actor_sha256=policy,
                    collect_ns=perf_counter_ns() - start,
                    forward_ns=sum(times["forward_ns"]),
                    env_ns=sum(times["step_ns"]),
                    train_ticks=replay.ticks,
                    **_outcome(row),
                )
            )
            if replay.count < WARMUP:
                continue

            ids = replay.draw()
            batch = replay.read(ids)
            start = perf_counter_ns()
            stats = learner.update(batch)
            sampled_ticks += stats["sampled_ticks"]
            record(
                dict(
                    kind="update",
                    update_ns=perf_counter_ns() - start,
                    ids=ids.tolist(),
                    generations=(ids // CAPACITY).tolist(),
                    versions=batch["version"].tolist(),
                    max_version_lag=learner.steps - 1 - int(batch["version"].min()),
                    consumed_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
                    train_ticks=replay.ticks,
                    **stats,
                )
            )
            log.flush()
            if learner.steps == checkpoint_at:
                checkpoint = f"checkpoint-{learner.steps}.pt"
                _save(out / checkpoint, learner, replay, plan)
            done = learner.steps == updates or (
                tick_budget is not None and replay.ticks >= tick_budget
            )
            if learner.steps % EVAL_INTERVAL == 0 or done:
                validation = evaluate("val", False)
            if done:
                break
        validation["random"] = baseline["random"]
        test = evaluate("test", True) if heldout else None
    elapsed_ns = perf_counter_ns() - started
    result = {
        "plan": plan,
        "plan_sha256": state_digest(plan),
        "update_cap": updates,
        "tick_budget": tick_budget,
        "steps": learner.steps,
        "ticks": replay.ticks,
        "initial_step": initial_step,
        "initial_ticks": initial_ticks,
        "sampled_ticks": sampled_ticks,
        "elapsed_ns": elapsed_ns,
        "ticks_per_second": (replay.ticks - initial_ticks) * 1e9 / elapsed_ns,
        "updates_per_second": (learner.steps - initial_step) * 1e9 / elapsed_ns,
        "digest": learner.digest(),
        "state_sha256": state_digest(_state(learner, replay, plan)),
        "actor_sha256": actor_hash(actor),
        "checkpoint": checkpoint,
        "initial_validation": baseline,
        "validation": validation,
        "heldout": test,
    }
    _write_json(out / "training.json", result)
    return result
