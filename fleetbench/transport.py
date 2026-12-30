"""Single-node joint-episode transport. Only the driver grants slot ownership."""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import math
import multiprocessing as mp
import os
import pickle
import secrets
import sys
import tempfile
import time
from collections import deque
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import psutil
import torch

from .world import validate


def _ms(ns):
    return ns / 1_000_000


def _positive(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0


def _digest(rows):
    return hashlib.sha256(memoryview(rows).cast("B")).hexdigest()


def _resources():
    p = psutil.Process()
    cpu = p.cpu_times()
    try:
        pss = getattr(p.memory_full_info(), "pss", None)
    except (psutil.Error, AttributeError):
        pss = None
    return {
        "pid": p.pid,
        "rss": p.memory_info().rss,
        "pss": pss,
        "cpu_s": cpu.user + cpu.system,
        "threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }


def _shm():
    if sys.platform != "linux" or not Path("/dev/shm").is_dir():
        return None
    stat = os.statvfs("/dev/shm")
    fs = next(
        (
            line.split()[2]
            for line in Path("/proc/mounts").read_text().splitlines()
            if line.split()[1] == "/dev/shm"
        ),
        None,
    )
    return {
        "fs": fs,
        "capacity": stat.f_frsize * stat.f_blocks,
        "free": stat.f_frsize * stat.f_bavail,
        "readonly": bool(stat.f_flag & os.ST_RDONLY),
    }


@contextlib.contextmanager
def _slot_file(nbytes):
    status = _shm()
    if not status or status["fs"] != "tmpfs" or status["readonly"]:
        raise OSError("PS and RS require a writable Linux tmpfs mounted at /dev/shm")
    # Reject before mapping. An overcommitted tmpfs write can take down the process.
    if nbytes > status["free"] - min(64 << 20, status["capacity"] // 10):
        raise MemoryError("insufficient /dev/shm capacity after headroom")
    fd, name = tempfile.mkstemp(dir="/dev/shm", prefix="fleet-marl-")
    try:
        os.posix_fallocate(fd, 0, nbytes)
        yield name
    finally:
        os.close(fd)
        Path(name).unlink(missing_ok=True)


_RAY = None
_LOCAL_TOKEN = secrets.token_hex(32)


@contextlib.contextmanager
def local_ray(workers):
    """One private, single-node Ray instance for a block of paired runs."""
    # Keep Ray's local credentials and telemetry settings scoped to this runtime.
    settings = {
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER": "0",
        "RAY_AUTH_TOKEN": _LOCAL_TOKEN,
    }
    saved = {k: os.environ.get(k) for k in settings}
    os.environ.update(settings)
    try:
        with _start_ray(workers) as details:
            yield details
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def _start_ray(workers):
    global _RAY
    start = clock()
    if not _positive(workers):
        raise ValueError("positive worker count required")
    # Ray resolves localhost to a routable address in cluster mode, even on Linux.
    import ray
    from ray._private.services import resolve_ip_for_localhost

    if ray.is_initialized() or _RAY is not None:
        raise RuntimeError("refusing to reuse or stop a different Ray runtime")
    if resolve_ip_for_localhost("127.0.0.1") not in ("127.0.0.1", "::1"):
        raise RuntimeError("start in a fresh process with RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=0")
    budget = 128 << 20
    try:
        ray.init(
            address="local",
            _node_ip_address="127.0.0.1",
            num_cpus=workers,
            num_gpus=0,
            object_store_memory=budget,
            include_dashboard=False,
            log_to_driver=False,
            logging_level="ERROR",
        )
        nodes = [n for n in ray.nodes() if n["Alive"]]
        if len(nodes) != 1 or nodes[0]["NodeManagerAddress"] not in ("127.0.0.1", "::1"):
            raise RuntimeError("expected a single local Ray node")
        _RAY = {
            "ray_version": ray.__version__,
            "workers": workers,
            "object_store_bytes": budget,
            "node": nodes[0]["NodeID"],
            "init_ms": _ms(clock() - start),
        }
        yield _RAY
    finally:
        _RAY = None
        ray.shutdown()


def _store_stats():
    # Optional version-sensitive instrumentation, never on the hot path.
    try:
        import ray
        from ray._private.internal_api import get_memory_info_reply

        node = next(n for n in ray.nodes() if n["Alive"])
        stats = get_memory_info_reply(
            None, node["NodeManagerAddress"], node["NodeManagerPort"], timeout_seconds=2
        ).store_stats
        return {
            k: int(getattr(stats, k))
            for k in (
                "object_store_bytes_used",
                "object_store_bytes_fallback",
                "spilled_bytes_total",
                "spilled_objects_total",
                "restored_bytes_total",
            )
        }
    except Exception as exc:  # noqa: BLE001 - optional Ray telemetry varies by version
        return {"unavailable": type(exc).__name__}


@dataclass(frozen=True)
class _Request:
    slot: int
    generation: int
    offset: int
    items: tuple
    policy: str | None
    epsilon: float
    sender_ms: float
    submit_ns: int
    depth: int


class _Worker:
    """Serial producer shared by the direct, spawn and Ray front ends."""

    def __init__(self, worker, task, corpus, path, credits, max_batch, node):
        torch.set_num_threads(1)
        self.worker, self.task, self.corpus = worker, task, corpus
        if node is not None:
            import ray

            if ray.get_runtime_context().get_node_id() != node:
                raise RuntimeError("worker is not on the driver's node")
        self.credits, self.max_batch = credits, max_batch
        self.last = [0] * credits
        self.policy = None
        self.slots = None
        if path:
            self.slots = np.memmap(path, dtype=task.dtype(), mode="r+").reshape(-1, max_batch)

    def execute(self, command):
        if command is None:
            return _resources()
        if isinstance(command, bytes):
            # Private in-process snapshot sent by this driver, never a file or URL.
            from .collector import actor_hash

            self.actor = pickle.loads(command).eval()
            self.policy = actor_hash(self.actor)
            return self.policy

        req = command
        start = clock()
        worker, index = divmod(req.slot, self.credits)
        if (
            worker != self.worker
            or req.generation != self.last[index] + 1
            or not 0 < len(req.items) <= self.max_batch
            or req.policy != self.policy
        ):
            raise RuntimeError("stale ownership, bounds or policy mismatch")
        self.last[index] = req.generation
        timing = {}
        if self.corpus is not None:
            rows = self.corpus[list(req.items)]
        else:
            from .collector import collect_batch

            rows, timing = collect_batch(self.task, self.actor, req.items, req.epsilon)
        ready = clock()
        if req.sender_ms:
            time.sleep(req.sender_ms / 1000)
        packed = clock()
        digest = _digest(rows)
        payload = rows
        if self.slots is not None:
            self.slots[req.slot, : len(rows)] = rows
            payload = None
        return (
            req,
            digest,
            payload,
            {
                "worker": worker,
                "nbytes": rows.nbytes,
                "queue_ms": _ms(start - req.submit_ns),
                "service_ms": _ms(ready - start),
                "sender_sleep_ms": _ms(packed - ready),
                "packing_ms": _ms(clock() - packed),
                "timing": timing,
                "done_ns": clock(),
            },
        )


def _pipe_main(connection, args):
    with connection:
        worker = _Worker(*args)
        while True:
            try:
                command = connection.recv()
            except EOFError:
                return
            try:
                connection.send((True, worker.execute(command)))
            except Exception as exc:  # noqa: BLE001 - report worker failure before exit
                connection.send((False, f"{type(exc).__name__}: {exc}"))
                return


def _exchange(connection, command):
    connection.send(command)
    ok, result = connection.recv()
    if not ok:
        raise RuntimeError(result)
    return result


def _close_pipe(connection, process, executor):
    executor.shutdown(wait=False, cancel_futures=True)
    connection.close()
    process.join(timeout=0.5)
    if process.is_alive():
        process.terminate()
        process.join(timeout=1)
    if process.is_alive():
        process.kill()
        process.join(timeout=1)
    process.close()


def _ray_path(ref):
    try:
        from ray.experimental import get_local_object_locations

        entry = get_local_object_locations([ref]).get(ref)
        if entry and "node_ids" in entry and entry.get("object_size") is not None:
            return {
                "ray_return": "object_store" if entry["node_ids"] else "inline",
                "ray_object_bytes": int(entry["object_size"]),
            }
    except (ImportError, AttributeError, RuntimeError):
        pass
    return {"ray_return": "unknown", "ray_object_bytes": None}


class Transport:
    """One driver, bounded calls per producer and one drained barrier per API call."""

    def __init__(self, arm, task, corpus, workers=1, credits=1, max_batch=8, timeout=60):
        if arm not in ("L", "P", "PS", "R", "RS"):
            raise ValueError("unknown transport arm")
        if (
            not all(map(_positive, (workers, credits, max_batch)))
            or (arm == "L" and workers != 1)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("invalid topology or timeout")
        self.arm, self.task = arm, task
        self.workers, self.credits, self.max_batch = map(int, (workers, credits, max_batch))
        self.timeout = timeout
        self.ray = arm.startswith("R")
        self.shared = arm.endswith("S")
        self.corpus = corpus
        self.slots = None
        self.generation = [0] * (self.workers * self.credits)
        self.info = {
            "arm": arm,
            "workers": self.workers,
            "credits": self.credits,
            "max_batch": self.max_batch,
            "slot_bytes": 0,
            "shm": _shm(),
        }
        self._stack = contextlib.ExitStack()
        self._active = False
        self._failed = False
        self._senders = []

    def __enter__(self):
        if self._senders:
            raise RuntimeError("transport is single-use")
        start = clock()
        try:
            # Remove the directory entry once every actor has mapped its slots.
            # Open mappings survive unlink and disappear on process exit.
            with contextlib.ExitStack() as startup_files:
                self._start(startup_files)
                self.info["workers_start"] = self._barrier(None)
            self.info["startup_ms"] = _ms(clock() - start)
            self._active = True
            return self
        except BaseException:
            self._stack.close()
            self.slots = None
            raise

    def _start(self, startup_files):
        if self.corpus is not None:
            if self.corpus.dtype != self.task.dtype() or self.corpus.ndim != 1:
                raise ValueError("wrong corpus schema")
            self.corpus = self.corpus.copy()
            specs = list(zip(*(self.corpus[key] for key in ("episode", "seed", "version"))))
            validate(self.task, self.corpus, specs, split="train")
            self.corpus.flags.writeable = False
            self.hashes = [_digest(self.corpus[i : i + 1]) for i in range(len(self.corpus))]
        source = self.corpus
        node = None
        if self.ray:
            runtime = _RAY or self._stack.enter_context(local_ray(self.workers))
            if runtime["workers"] < self.workers:
                raise ValueError("insufficient Ray CPUs")
            import ray

            self.info["ray"] = runtime
            self.info["store_start"] = _store_stats()
            node = runtime["node"]
            actor_type = ray.remote(num_cpus=1, max_restarts=0, max_task_retries=0)(_Worker)
            if source is not None:
                source = ray.put(source)
        path = None
        if self.shared:
            size = len(self.generation) * self.max_batch * self.task.dtype().itemsize
            self.info["slot_bytes"] = size
            path = startup_files.enter_context(_slot_file(size))
            self.slots = np.memmap(path, dtype=self.task.dtype(), mode="r").reshape(
                -1, self.max_batch
            )
        for worker in range(self.workers):
            args = (worker, self.task, source, path, self.credits, self.max_batch, node)
            if self.ray:
                actor = actor_type.remote(*args)
                self._stack.callback(ray.kill, actor, no_restart=True)
                self._senders.append(actor.execute.remote)
            elif self.arm == "L":
                local = _Worker(*args)

                def direct(command, local=local):
                    future = futures.Future()
                    future.set_result(local.execute(command))
                    return future

                self._senders.append(direct)
            else:
                ctx = mp.get_context("spawn")
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_pipe_main, args=(child, args), daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                executor = futures.ThreadPoolExecutor(max_workers=1)
                self._stack.callback(_close_pipe, parent, process, executor)
                self._senders.append(
                    lambda cmd, ex=executor, conn=parent: ex.submit(_exchange, conn, cmd)
                )

    def __exit__(self, exc_type, exc, tb):
        start = clock()
        self._active = False
        with self._stack:
            if exc_type is None and not self._failed:
                self.info["workers_end"] = self._barrier(None)
                if self.ray:
                    self.info["store_end"] = _store_stats()
            self.slots = None
        self.info["close_ms"] = _ms(clock() - start)

    def _barrier(self, command):
        handles = [send(command) for send in self._senders]
        if self.ray:
            import ray

            return ray.get(handles, timeout=self.timeout)
        if futures.wait(handles, timeout=self.timeout).not_done:
            raise TimeoutError("worker barrier timed out")
        return [h.result() for h in handles]

    def _next(self, handles, timeout):
        if self.ray:
            import ray

            ready, _ = ray.wait(list(handles), num_returns=1, timeout=timeout)
            if ready:
                ref = ready[0]
                return ref, ray.get(ref, timeout=timeout), _ray_path(ref)
        else:
            ready, _ = futures.wait(handles, timeout, return_when=futures.FIRST_COMPLETED)
            if ready:
                ref = next(iter(ready))
                return ref, ref.result(), {}
        return None

    def fetch(self, ids, k=1, q=1, sender_ms=0, eligibility_ms=0):
        """Read by zero-based corpus position. Sampling with replacement is valid."""
        ids = tuple(ids)
        if self.corpus is None or any(
            not isinstance(i, (int, np.integer))
            or isinstance(i, bool)
            or not 0 <= i < len(self.corpus)
            for i in ids
        ):
            raise ValueError("invalid frozen replay request")
        return self._run(tuple(map(int, ids)), None, 0.0, k, q, sender_ms, eligibility_ms)

    def rollout(self, specs, actor, epsilon, k=1, q=1, sender_ms=0, eligibility_ms=0):
        """Collect fresh training episodes with a verified CPU snapshot at a barrier."""
        from .world import check_specs

        specs = tuple(tuple(s) for s in specs)
        check_specs(specs)
        if (
            self.corpus is not None
            or not 0 <= epsilon <= 1
            or actor is None
            or len({s[2] for s in specs}) != 1
        ):
            raise ValueError("expected one fresh policy version")
        return self._run(specs, actor, epsilon, k, q, sender_ms, eligibility_ms)

    def _run(self, items, actor, epsilon, k, q, sender_ms, eligibility_ms):
        if not self._active or self._failed:
            raise RuntimeError("use a fresh active transport")
        if (
            not items
            or not _positive(k)
            or k > self.max_batch
            or not _positive(q)
            or q > self.credits
            or any(not math.isfinite(v) or v < 0 for v in (sender_ms, eligibility_ms))
        ):
            raise ValueError("invalid work, credit or delay")
        if sender_ms + eligibility_ms >= self.timeout * 1000:
            raise TimeoutError("requested delay exceeds delivery timeout")
        self._failed = True  # a failed round may have in-flight writes, never reuse its credits
        policy = None
        publish = 0.0
        if actor is not None:
            from .collector import actor_hash

            start = clock()
            if any(t.device.type != "cpu" for t in actor.state_dict().values()):
                raise ValueError("live producers require a CPU snapshot")
            policy = actor_hash(actor)
            if any(p != policy for p in self._barrier(pickle.dumps(actor))):
                raise RuntimeError("worker policy snapshot mismatch")
            publish = _ms(clock() - start)
        rows, events = self._drain(items, policy, epsilon, k, q, sender_ms, eligibility_ms)
        events[0]["publish_ms"] = publish
        self._failed = False
        return rows, events

    def _accept(self, req, reply, output):
        returned, digest, payload, event = reply
        count = len(req.items)
        target = output[req.offset : req.offset + count]
        if (
            req != returned
            or event["worker"] != req.slot // self.credits
            or target.nbytes != event["nbytes"]
            or self.shared != (payload is None)
        ):
            raise RuntimeError("invalid response descriptor")
        data = self.slots[req.slot, :count] if self.shared else payload
        if data.shape != target.shape or data.dtype != target.dtype:
            raise ValueError("invalid response schema")
        target[:] = data
        if _digest(target) != digest:
            raise ValueError("corrupt payload")
        if self.corpus is None:
            validate(self.task, target, req.items, split="train")
        elif any(_digest(target[i : i + 1]) != self.hashes[idx] for i, idx in enumerate(req.items)):
            raise ValueError("replay bytes differ from the admitted corpus")
        return digest, event

    def _drain(self, items, policy, epsilon, k, q, sender_ms, eligibility_ms):
        output = np.empty(len(items), dtype=self.task.dtype())
        # Interleave workers before assigning a second credit to anyone.
        free = deque(w * self.credits + i for i in range(q) for w in range(self.workers))
        active, pending, held, events = {}, {}, [], []
        offset = waited = 0
        while offset < len(items) or active:
            while free and offset < len(items):
                slot = free.popleft()
                self.generation[slot] += 1
                req = _Request(
                    slot,
                    self.generation[slot],
                    offset,
                    items[offset : offset + k],
                    policy,
                    epsilon,
                    sender_ms,
                    clock(),
                    len(active) + 1,
                )
                active[slot] = req
                pending[self._senders[slot // self.credits](req)] = slot
                offset += k

            now = clock()
            deadline = min(r.submit_ns for r in active.values()) + self.timeout * 1e9
            if now >= deadline:
                raise TimeoutError(f"delivery deadline exceeded, outstanding slots {list(active)}")
            if held and held[0][0] <= now:
                _, slot, received, reply, path = heapq.heappop(held)
                req = active.pop(slot)
                digest, event = self._accept(req, reply, output)
                ack = clock()
                if ack - req.submit_ns >= self.timeout * 1e9:
                    raise TimeoutError("deadline exceeded during validation")
                event.update(path)
                event.update(
                    arm=self.arm,
                    offset=req.offset,
                    slot=slot,
                    generation=req.generation,
                    k=len(req.items),
                    q=q,
                    nbytes=len(req.items) * output.itemsize,
                    depth=req.depth,
                    policy=policy,
                    digest=digest,
                    submit_ns=req.submit_ns,
                    ack_ns=ack,
                    age_ms=_ms(ack - req.submit_ns),
                    wait_ms=_ms(waited),
                    driver_hold_ms=_ms(now - received),
                    copy_check_ms=_ms(ack - now),
                    post_service_ms=_ms(ack - event["done_ns"]),
                    sender_ms=sender_ms,
                    eligibility_ms=eligibility_ms,
                )
                events.append(event)
                waited = 0
                free.append(slot)  # The next generation sent to this slot acknowledges the copy.
                continue

            wake = min(deadline, held[0][0]) if held else deadline
            timeout = (wake - now) / 1e9
            if pending:
                result = self._next(pending, timeout)
                if result is not None:
                    handle, reply, path = result
                    received = clock()
                    heapq.heappush(
                        held,
                        (
                            received + eligibility_ms * 1e6,
                            pending.pop(handle),
                            received,
                            reply,
                            path,
                        ),
                    )
            else:
                time.sleep(timeout)
            waited += clock() - now
        return output, events
