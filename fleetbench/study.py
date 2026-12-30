"""Paired replay and matched online rounds. The driver owns all learner updates."""

import copy
import hashlib
import json
from contextlib import nullcontext
from time import perf_counter_ns as clock

import numpy as np
import psutil

from .collector import actor_hash, audit, collect_batch
from .learner import Learner, state_digest
from .records import tails, write
from .world import validate


def digest(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def corpus(task, seed, n=64):
    """Regenerable from seed and recorded dependencies. Never tunes on test seeds."""
    specs = [(i, 10_000 + seed * 1000 + i, 0) for i in range(n)]
    actor = Learner(task, seed).actor.eval()
    data, _ = collect_batch(task, actor, specs, 1.0)
    validate(task, data, specs, split="train")
    audit(task, data[:2], specs[:2])
    data.flags.writeable = False
    return data


def negative(task, seed, batch, device="cpu"):
    """Fault injection *after* trusted transport validation. Keys stay unchanged."""
    changed = batch.copy()
    before = int(changed["action"][0, 0, 0])
    changed["action"][0, 0, 0] = (before + 1) % 5
    pair = []
    for rows in [batch, changed]:
        learner = Learner(task, seed, device)
        initial = actor_hash(learner.actor)
        stats = learner.update(rows)
        final = actor_hash(learner.actor)
        if initial == final or stats["grad_norm"] <= 0:
            raise ValueError("uninformative control, no actor update")
        pair.append(dict(input_sha256=digest(rows), initial=initial, actor=final, **stats))
    if pair[0]["initial"] != pair[1]["initial"] or any(
        pair[0][k] == pair[1][k] for k in ("input_sha256", "actor", "loss")
    ):
        raise ValueError("action perturbation did not change consumed work and update")
    return {
        "episode": int(batch["episode"][0]),
        "tick": 0,
        "agent": 0,
        "before": before,
        "after": (before + 1) % 5,
        "clean": pair[0],
        "perturbed": pair[1],
    }


def compare(runs):
    """Hard parity gate before within-seed inference. Bootstrap paired rate ratios."""
    results = {}
    for consumer in sorted({r["consumer"] for r in runs}):
        group = [r for r in runs if r["consumer"] == consumer]
        arms = sorted({r["arm"] for r in group})
        seeds = sorted({r["seed"] for r in group})
        cells = {(r["arm"], r["seed"]): r for r in group}
        if len(cells) != len(group) or len(cells) != len(seeds) * len(arms) or "L" not in arms:
            raise ValueError("incomplete or duplicated pairing")
        for seed in seeds:
            for arm in arms:
                if cells[arm, seed]["work"] != cells["L", seed]["work"]:
                    raise ValueError(f"work mismatch {consumer} {arm} at seed {seed}")
        contrasts = {}
        for ref, arm in [("L", a) for a in arms if a != "L"] + [("P", "PS"), ("R", "RS")]:
            if ref not in arms or arm not in arms:
                continue
            ratios = np.array([cells[arm, s]["rate"] / cells[ref, s]["rate"] for s in seeds])
            ci = None
            if len(seeds) > 1:
                draws = np.random.default_rng(911).choice(ratios, (10000, len(seeds)))
                ci = np.percentile(np.median(draws, axis=1), [2.5, 97.5]).tolist()
            contrasts[f"{arm}/{ref}"] = {
                "seeds": seeds,
                "ratios": ratios.tolist(),
                "median": float(np.median(ratios)),
                "bootstrap95": ci,
            }
        results[consumer] = contrasts
    return results


def _trial(task, pool, seed, arm, consumer, plan, device, warmup, k, q):
    live = consumer == "live"
    learner = None if consumer == "noop" else Learner(task, seed, device)
    initial = learner.digest() if learner else None
    stream = hashlib.sha256()
    events = []
    fresh = 0
    actor = copy.deepcopy(learner.actor).cpu().eval() if live else None
    for step, ids in enumerate(plan):
        start = clock()
        meta = {}
        if live:
            actor.load_state_dict(learner.actor.state_dict())
            specs = [(i, 10_000 + 100_000 * seed + i, learner.steps) for i in ids]
            eps = max(0.05, 1 - fresh / 10000)
            meta = {"actor_sha256": actor_hash(actor), "version": learner.steps, "epsilon": eps}
            rows, deliveries = pool.rollout(specs, actor, eps, k=k, q=q)
        else:
            rows, deliveries = pool.fetch(ids, k=k, q=q)
        fetched = clock()
        if rows["episode"].tolist() != ids:
            raise ValueError("unplanned sample keys")
        stream.update(memoryview(rows).cast("B"))
        ticks = int(rows["valid"].sum())
        fresh += ticks
        active = int((rows["alive"][:, :-1] & rows["valid"][:, :, None]).sum())
        ready = clock()
        stats = learner.update(rows) if learner else {}
        end = clock()
        events.append(
            dict(
                seed=seed,
                arm=arm,
                consumer=consumer,
                index=step,
                ids=ids,
                warmup=step < warmup,
                ticks=ticks,
                active=active,
                bytes=rows.nbytes,
                fetch_ms=(fetched - start) / 1e6,
                check_ms=(ready - fetched) / 1e6,
                update_ms=(end - ready) / 1e6,
                total_ms=(end - start) / 1e6,
                deliveries=deliveries,
                **meta,
                **stats,
            )
        )
        if live and step == 0:
            audit(task, rows[:1], specs[:1])
    timed = events[warmup:]
    seconds = sum(e["total_ms"] for e in timed) / 1000
    ticks = sum(e["ticks"] for e in timed)
    sampled = sum(len(e["ids"]) for e in timed)
    work = {
        "initial": initial,
        "consumed": stream.hexdigest(),
        "plan": state_digest(plan),
        "final": learner.digest() if learner else None,
        "updates": learner.steps if learner else 0,
        "ticks": fresh,
        "loss_sha256": state_digest([e.get("loss") for e in events]),
    }
    rates = {"noop": sampled / seconds, "learner": len(timed) / seconds, "live": ticks / seconds}
    units = {"noop": "episodes/s", "learner": "updates/s", "live": "unique ticks/s"}
    durations = {
        key: tails(e[key] for e in timed)
        for key in ("fetch_ms", "check_ms", "update_ms", "total_ms")
    }
    durations.update(
        {
            key: tails(d[key] for e in timed for d in e["deliveries"])
            for key in ("age_ms", "service_ms", "wait_ms")
        }
    )
    return {
        "arm": arm,
        "consumer": consumer,
        "seed": seed,
        "work": work,
        "rate": rates[consumer],
        "unit": units[consumer],
        "timed_s": seconds,
        "timed_rounds": len(timed),
        "ticks_per_s": ticks / seconds,
        "decisions_per_s": sum(e["active"] for e in timed) / seconds,
        "logical_bytes_per_s": sum(e["bytes"] for e in timed) / seconds,
        "warmup_ms": sum(e["total_ms"] for e in events[:warmup]),
        "timings": durations,
    }, events


def run(out, task, seed, arms, workers, k, q, updates, warmup, device, replicates, live=False):
    from .transport import Transport, local_ray

    if (
        "L" not in arms
        or len(set(arms)) != len(arms)
        or not 0 <= warmup < updates
        or min(workers, k, q, replicates) < 1
        or k > 8
        or q > 16
    ):
        raise ValueError("unique arms including L, positive counts, K<=8, Q<=16, warmup < updates")
    consumers = ["live"] if live else ["noop", "learner"]
    runs = []
    receipt = []
    partial = out / "plans.partial"

    def persist():
        temp = partial.with_suffix(".writing")
        write(temp, receipt)
        temp.replace(partial)

    cluster = local_ray(workers) if {"R", "RS"}.intersection(arms) else nullcontext()
    with cluster as details, (out / "events.jsonl").open("x", encoding="utf8") as log:
        for s in range(seed, seed + replicates):
            rng = np.random.default_rng([s, 118])
            data = None if live else corpus(task, s)
            plan = (
                np.arange(updates * 8).reshape(-1, 8)
                if live
                else rng.integers(len(data), size=(updates, 8))
            ).tolist()
            order = list(arms)
            rng.shuffle(order)
            receipt.append(
                {
                    "seed": s,
                    "order": order,
                    "plan": plan,
                    "corpus_sha256": digest(data) if data is not None else None,
                }
            )
            persist()
            for arm in order:
                start = clock()
                with Transport(
                    arm, task, data, workers=workers if arm != "L" else 1, credits=q, max_batch=k
                ) as pool:
                    cold = (clock() - start) / 1e6
                    if not live:
                        first, _ = pool.fetch(plan[0], k=k, q=q)
                        if digest(first) != digest(data[plan[0]]):
                            raise ValueError("received unexpected payload")
                        receipt[-1].setdefault("controls", {})[arm] = negative(
                            task, s, first, device
                        )
                        persist()
                    for label in rng.permutation(consumers).tolist():
                        start = clock()
                        process = psutil.Process()
                        cpu = process.cpu_times()
                        trial, events = _trial(
                            task, pool, s, arm, label, plan, device, warmup, k, q
                        )
                        after = process.cpu_times()
                        trial.update(
                            cold_ms=cold,
                            trial_ms=(clock() - start) / 1e6,
                            driver_cpu_s=after.user + after.system - cpu.user - cpu.system,
                            driver_rss=process.memory_info().rss,
                            transport=pool.info,
                        )
                        for event in events:
                            log.write(
                                json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n"
                            )
                        log.flush()
                        runs.append(trial)
                    drain = clock()
                drain_ms = (clock() - drain) / 1e6
                for trial in runs[-len(consumers) :]:
                    trial["drain_ms"] = drain_ms
                    trial["transport"] = pool.info
            block = [r for r in runs if r["seed"] == s]
            if not live:
                for arm in arms:
                    pair = [r for r in block if r["arm"] == arm]
                    if pair[0]["work"]["consumed"] != pair[1]["work"]["consumed"]:
                        raise ValueError("consumers received different work")
            compare(block)
    partial.replace(out / "plans.json")
    summary = {
        "runs": runs,
        "paired": compare(runs),
        "ray": details,
        "workers": workers,
        "k": k,
        "q": q,
        "batch": 8,
        "warmup_rounds": warmup,
        "split": "train",
        "schema": 1,
    }
    write(out / "comparison.json", summary)
    return summary
