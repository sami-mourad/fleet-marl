"""Headless Half Field Offense ordering probe. Run only against the pinned local build."""

import argparse
import ctypes
import hashlib
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import time
from multiprocessing.connection import wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.hfo_roster import roster_view

CLOCK = time.monotonic_ns
ROSTERS = {1: [11], 2: [7, 11], 3: [7, 8, 11]}


def log(f, event):
    f.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")
    f.flush()


def act(n, u, step, still):
    # HFO MOVE_TO uses normalized field coordinates. Fix roles by the handshake.
    if n == 1 or still:
        return [1, 15.0 if step % 2 == 0 else -15.0]
    targets = {7: (-0.20, 0), 8: (-0.08, -0.05), 11: (0.30, 0.30)}
    if step >= 55:
        targets.update({8: (0.42, -0.36), 11: (-0.08, 0.06)})
    return [5, *targets[u]]


def worker(hfo_root, out, port, idx, pipe, trace):
    if trace:
        os.environ["FLEET_TRACE"] = "1"
    else:
        os.environ.pop("FLEET_TRACE", None)
    os.environ.update(HOME=str(out / "home"), OPENBLAS_NUM_THREADS="1")
    os.chdir(out)
    for fd, suffix in [(1, "out"), (2, "err")]:
        with open(out / f"client-{idx}.{suffix}", "xb") as f:
            os.dup2(f.fileno(), fd)
    sys.path.insert(0, str(hfo_root))
    import hfo

    env = hfo.HFOEnvironment()
    for name, typ in [("fleetCycle", ctypes.c_long), ("fleetSide", ctypes.c_int)]:
        func = getattr(hfo.hfo_lib, name)
        func.argtypes = [ctypes.c_void_p]
        func.restype = typ
    env.connectToServer(
        hfo.HIGH_LEVEL_FEATURE_SET,
        str(hfo_root / "bin/teams/base/config/formations-dt"),
        port,
        "127.0.0.1",
        "base_left",
        False,
    )

    def state():
        obs = env.getState()
        return {
            "client": idx,
            "unum": env.getUnum(),
            "side": hfo.hfo_lib.fleetSide(env.obj),
            "cycle": hfo.hfo_lib.fleetCycle(env.obj),
            "obs": obs.tolist(),
            "digest": hashlib.sha256(obs.tobytes()).hexdigest(),
        }

    pipe.send({**state(), "teammates": env.getNumTeammates(), "opponents": env.getNumOpponents()})
    while True:
        msg = pipe.recv()
        if msg is None:
            break
        if msg["lag_ms"]:
            time.sleep(msg["lag_ms"] / 1000)
        source = hfo.hfo_lib.fleetCycle(env.obj)
        if source != msg["source_cycle"]:
            raise ValueError("actor state changed before issue")
        start = CLOCK()
        env.act(*msg["command"])
        issued = CLOCK()
        result = env.step()
        returned = CLOCK()
        pipe.send(
            {
                **msg,
                **state(),
                "begin_ns": start,
                "issued_ns": issued,
                "returned_ns": returned,
                "status": result,
            }
        )


def gather(pipes, timeout):
    pending = set(pipes)
    deadline = time.monotonic() + timeout
    while pending:
        keys = wait(pending, max(0, deadline - time.monotonic()))
        if not keys:
            missing = [i for i, p in enumerate(pipes) if p in pending]
            raise TimeoutError(f"client barrier missing {missing}")
        for pipe in keys:
            pending.remove(pipe)
            row = pipe.recv()
            if row["client"] != pipes.index(pipe):
                raise ValueError("wrong client pipe")
            yield row


def annotate(row, roster):
    if row["side"] != 1 or row["unum"] not in roster:
        raise ValueError("unexpected player identity")
    peers = [u for u in roster if u != row["unum"]]
    view = roster_view(row["obs"], peers)
    return {
        **row,
        "raw_ids": list(view.raw_ids),
        "ids": list(view.ids),
        "source_slots": list(view.source_slots),
    }


def ports(port):
    if not 1024 <= port <= 65533:
        raise ValueError("need three unprivileged ports")
    socks = []
    try:
        for i in range(3):
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            socks.append(sock)
            sock.bind(("127.0.0.1", port + i))
    finally:
        for sock in socks:
            sock.close()


def run(
    hfo_root,
    out,
    port,
    n=3,
    steps=125,
    seed=37,
    reverse=False,
    late=0,
    still=False,
    asynchronous=False,
    trace=True,
    withhold=False,
):
    hfo_root = hfo_root.resolve()
    out = out.resolve()
    roster = ROSTERS[n]
    if not 1 <= steps <= 10000 or not 0 <= late <= 2000 or not 0 <= seed < 2**31:
        raise ValueError("invalid run plan")
    if any(x.isspace() for x in str(hfo_root)):
        raise ValueError("upstream trainer requires an HFO binary path without spaces")
    ports(port)
    out.mkdir(parents=True, exist_ok=False)
    (out / "home").mkdir()
    args = [
        "--headless",
        "--offense-agents",
        str(n),
        "--seed",
        str(seed),
        "--port",
        str(port),
        "--deterministic",
        "--fullstate",
        "--no-logging",
        "--frames-per-trial",
        "115",
        "--untouched-time",
        "400",
        "--verbose",
    ]
    if asynchronous:
        args += ["--no-sync"]
    env = {
        **os.environ,
        "HOME": str(out / "home"),
        "RCSS_CONF_DIR": str(out / "home") + "/",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    env.pop("FLEET_TRACE", None)
    if trace:
        env["FLEET_TRACE"] = "1"
    clients = {}
    ctx = multiprocessing.get_context("spawn")
    with (
        (out / "server.out").open("xb") as stdout,
        (out / "server.err").open("xb") as stderr,
        (out / "events.jsonl").open("x") as f,
    ):
        server = subprocess.Popen(
            [sys.executable, "-u", str(hfo_root / "bin/HFO"), *args],
            cwd=out,
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        order = list(range(n))
        if reverse:
            order.reverse()
        log(
            f,
            {
                "kind": "start",
                "ns": CLOCK(),
                "seed": seed,
                "port": port,
                "n": n,
                "steps": steps,
                "order": order,
                "late": late,
                "still": still,
                "asynchronous": asynchronous,
                "trace": trace,
                "withhold": withhold,
                "args": args,
                "pid": server.pid,
            },
        )
        try:
            for count, i in enumerate(order, 1):
                deadline = time.monotonic() + 15
                while (out / "server.out").read_bytes().count(
                    b"Waiting for player-controlled agent"
                ) < count:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"server did not request player {i}")
                    time.sleep(0.02)
                parent, child = ctx.Pipe()
                client = ctx.Process(target=worker, args=(hfo_root, out, port, i, child, trace))
                client.start()
                child.close()
                clients[i] = (client, parent)
            pipes = [clients[i][1] for i in range(n)]
            cycles = {}
            roster_by_client = {}
            for r in gather(pipes, 20):
                row = annotate(r, roster)
                i = r["client"]
                if r["teammates"] != n - 1 or r["opponents"] != 0 or i in roster_by_client:
                    raise ValueError("unexpected handshake")
                roster_by_client[i] = r["unum"]
                cycles[i] = r["cycle"]
                log(f, dict(kind="connect", ns=CLOCK(), pid=clients[i][0].pid, **row))
            if sorted(roster_by_client.values()) != roster:
                raise ValueError("incomplete roster")
            epoch = decision = 0
            # Registration may complete during cycle 0 or 1. Synchronous
            # clients enter the crossing from cycle 2 after neutral actions.
            warm = 2 if asynchronous else 2 - min(cycles.values())
            if not asynchronous and (len(set(cycles.values())) != 1 or not 0 <= warm <= 2):
                raise ValueError("inconsistent initial barrier")
            for seq in range(-warm, steps):
                plan = {}
                for i in sorted(clients, reverse=bool(seq % 2)):
                    u = roster_by_client[i]
                    lag = late if u == roster[-1] and decision in (10, 32, 64, 83) else 0
                    plan[i] = {
                        "seq": seq,
                        "epoch": epoch,
                        "decision": decision,
                        "source_cycle": cycles[i],
                        "dispatch_ns": CLOCK(),
                        "command": [13] if seq < 0 else act(n, u, decision, still),
                        "lag_ms": lag,
                    }
                    if withhold and seq == 4 and u == roster[-1]:
                        log(
                            f,
                            {"kind": "withhold", "seq": seq, "client": i, "unum": u, "ns": CLOCK()},
                        )
                        continue
                    clients[i][1].send(plan[i])
                result = {}
                for row in gather(pipes, 0.35 if withhold and seq == 4 else 5):
                    i = row["client"]
                    if row["unum"] != roster_by_client[i] or any(
                        row[k] != v for k, v in plan[i].items()
                    ):
                        raise ValueError("reply identity or sequence changed")
                    if i in result:
                        raise ValueError("duplicate reply")
                    if not asynchronous and row["cycle"] != row["source_cycle"] + 1 + 3 * bool(
                        row["status"]
                    ):
                        raise ValueError("unexpected synchronous cycle jump")
                    result[i] = row["status"]
                    cycles[i] = row["cycle"]
                    log(
                        f,
                        dict(
                            kind="warmup" if seq < 0 else "step",
                            ns=CLOCK(),
                            **annotate(row, roster),
                        ),
                    )
                if set(result) != set(clients):
                    raise ValueError("missing participant")
                if not asynchronous and len(set(cycles.values())) != 1:
                    raise ValueError("inconsistent synchronous cycle")
                if 5 in result.values():
                    raise RuntimeError("server down")
                if len(set(result.values())) > 1:
                    raise ValueError("unmatched status")
                if seq < 0:
                    if result[0]:
                        raise ValueError("terminal during warmup")
                    continue
                decision += 1
                if result[0]:
                    epoch += 1
                    decision = 0
            print(out.name, n, steps, roster_by_client, epoch, flush=True)
        except BaseException as exc:
            log(
                f, {"kind": "failure", "ns": CLOCK(), "error": str(exc), "type": type(exc).__name__}
            )
            raise
        finally:
            for _, p in clients.values():
                try:
                    p.send(None)
                except OSError:
                    pass
            for client, p in clients.values():
                client.join(0.5)
                if client.is_alive():
                    client.kill()
                    client.join(2)
                p.close()
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            server.wait(2)
            log(
                f,
                {
                    "kind": "exit",
                    "ns": CLOCK(),
                    "server": server.returncode,
                    "clients": {i: c.exitcode for i, (c, _) in clients.items()},
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hfo_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=36500)
    parser.add_argument("--n", type=int, choices=ROSTERS, default=3)
    parser.add_argument("--steps", type=int, default=125)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--late", type=int, default=0)
    parser.add_argument("--still", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--asynchronous", action="store_true")
    parser.add_argument("--no-trace", action="store_false", dest="trace")
    run(**vars(parser.parse_args()))
