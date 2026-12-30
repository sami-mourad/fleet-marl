"""Round barriers, transport corruption and failure isolation."""

import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import Actor
from fleetbench.transport import Transport, _Request, _shm, _slot_file, _Worker, local_ray
from fleetbench.world import Task

SHM = _shm()
LINUX = pytest.mark.skipif(
    not SHM or SHM["readonly"] or SHM["fs"] != "tmpfs", reason="requires writable /dev/shm"
)
ARMS = ["L", "P", pytest.param("PS", marks=[pytest.mark.linux, LINUX])]


@pytest.fixture(scope="module")
def fixture():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    task = Task()
    specs = [(i, i + 5, 0) for i in range(4)]
    corpus, _ = collect_batch(task, None, specs, 0, teacher=True)
    yield task, specs, corpus
    torch.set_num_threads(previous)


def _replay(arm, fixture, workers):
    task, _, corpus = fixture
    ids = [3, 2, 0, 1, 0, 1, 2, 1, 3]
    with Transport(arm, task, corpus, workers=workers, credits=2, max_batch=4) as pool:
        rows, events = pool.fetch(ids, k=2, q=2, eligibility_ms=1)
        assert sorted(e["offset"] for e in events) == [0, 2, 4, 6, 8]
        assert sum(e["k"] for e in events) == len(ids)
        assert sum(e["nbytes"] for e in events) == rows.nbytes
        assert all(e["age_ms"] >= e["driver_hold_ms"] >= 1 for e in events)
        assert max(e["depth"] for e in events) <= workers * 2
        if pool.shared:
            assert pool.info["slot_bytes"] == workers * 2 * 4 * corpus.itemsize
            assert not Path(pool.slots.filename).exists()
        # Wrap every lease, including the one used by the final short delivery.
        _, more = pool.fetch([0] * 16, k=4, q=2)
        assert rows.tobytes() == corpus[ids].tobytes()
        assert rows.flags.owndata
        tokens = [(e["slot"], e["generation"]) for e in events + more]
        assert len(set(tokens)) == len(tokens)
        if pool.ray:
            assert all(e["ray_return"] in ("object_store", "inline", "unknown") for e in more)
    json.dumps(pool.info, allow_nan=False)
    assert pool.slots is None


def _live(arm, fixture):
    task, specs, _ = fixture
    with Transport(arm, task, None, credits=2) as pool:
        for v in (0, 1):
            actor = Actor(task).eval()
            requests = [(i, seed, v) for i, seed, _ in specs]
            rows, events = pool.rollout(requests, actor, 0.3, k=2, q=2)
            expected, _ = collect_batch(task, actor, requests, 0.3)
            assert rows.tobytes() == expected.tobytes()
            assert all(e["policy"] == actor_hash(actor) for e in events)
            assert sum(len(e["timing"]["step_ns"]) for e in events) == rows["valid"].sum()


@pytest.mark.parametrize("arm", ARMS)
def test_repeated_fetch_and_slot_reuse(arm, fixture):
    _replay(arm, fixture, workers=1 if arm == "L" else 2)


@pytest.mark.parametrize("arm", ARMS)
def test_live_policy_barrier(arm, fixture):
    _live(arm, fixture)


@pytest.mark.ray
@pytest.mark.linux
@LINUX
@pytest.mark.skipif(
    os.getenv("FLEET_TEST_RAY") != "1" or importlib.util.find_spec("ray") is None,
    reason="opt in with FLEET_TEST_RAY=1 and install Ray Core",
)
def test_single_node_ray_round_trips(fixture):
    with local_ray(1):
        for arm in ("R", "RS"):
            _replay(arm, fixture, workers=1)
            _live(arm, fixture)


def test_stale_token_and_wrong_writer(fixture):
    task, _, corpus = fixture
    worker = _Worker(0, task, corpus, None, 1, 1, None)
    req = _Request(0, 1, 0, (2,), None, 0.0, 0.0, 0, 1)
    reply = worker.execute(req)
    for wrong in (req, replace(req, slot=1), replace(req, generation=3)):
        with pytest.raises(RuntimeError, match="ownership"):
            worker.execute(wrong)
    with Transport("L", task, corpus) as pool:
        output = np.empty(1, task.dtype())
        with pytest.raises(RuntimeError, match="descriptor"):
            pool._accept(replace(req, generation=2), reply, output)
        reply[2]["action"][0, 0, 0] ^= 1
        with pytest.raises(ValueError, match="corrupt"):
            pool._accept(req, reply, output)


def test_frozen_receiver_checks_its_own_digest_and_refuses_reuse(fixture):
    task, _, corpus = fixture
    with Transport("L", task, corpus) as pool:
        pool.corpus.flags.writeable = True
        pool.corpus["action"][0, 0, 0] ^= 1
        with pytest.raises(ValueError, match="admitted corpus"):
            pool.fetch([0])
        with pytest.raises(RuntimeError, match="fresh active"):
            pool.fetch([1])


def test_reject_unadmitted_work(fixture):
    task, specs, corpus = fixture
    with Transport("L", task, corpus) as pool:
        for ids in ([-1], [4], [True], [], [0.1]):
            with pytest.raises(ValueError):
                pool.fetch(ids)
        for bad in ({"k": 9}, {"q": 2}, {"sender_ms": np.nan}, {"eligibility_ms": -1}):
            with pytest.raises(ValueError):
                pool.fetch([0], **bad)
        with pytest.raises(TimeoutError):
            pool.fetch([0], sender_ms=1e9)
        _, events = pool.fetch([1], sender_ms=1)
        assert events[0]["sender_sleep_ms"] >= 1
    with Transport("L", task, None) as pool:
        with pytest.raises(ValueError, match="duplicate"):
            pool.rollout(specs * 2, Actor(task), 0)
        with pytest.raises(ValueError, match="version"):
            pool.rollout([specs[0], (1, 7, 1)], Actor(task), 0)


def test_memory_rejection_without_allocation(monkeypatch):
    status = {"fs": "tmpfs", "readonly": False, "free": 20, "capacity": 100}
    monkeypatch.setattr("fleetbench.transport._shm", lambda: status)
    with pytest.raises(MemoryError), _slot_file(11):
        pytest.fail("oversubscribed slot was allocated")
    status["readonly"] = True
    with pytest.raises(OSError), _slot_file(1):
        pytest.fail("read-only slot was allocated")


class _LostActor(Actor):
    def tick(self, *args, **kwargs):
        raise SystemExit(0)  # exit only this spawned worker without returning a batch


def test_actor_loss_closes_pipe_and_aborts_round(fixture):
    task, specs, _ = fixture
    with Transport("P", task, None, timeout=15) as pool:
        with pytest.raises((EOFError, ConnectionError)):
            pool.rollout(specs, _LostActor(task), 0.5)
        with pytest.raises(RuntimeError, match="fresh active"):
            pool.rollout(specs, Actor(task), 0.5)
