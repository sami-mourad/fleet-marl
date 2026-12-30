"""Reconcile scripted HFO decisions, native calls, server acceptance and player histories."""

import argparse
import csv
import hashlib
import inspect
import io
import json
import math
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import hfo_live, hfo_study, hfo_view


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def settings(params):
    bound = inspect.signature(hfo_live.run).bind(None, None, None, **params)
    bound.apply_defaults()
    return bound.arguments


def check_joint(batch, roster, cycles, seq, epoch, decision, config):
    """Commit only complete batches with the expected provenance."""
    n = config["n"]
    require(
        len(batch) == n and sorted(r["client"] for r in batch) == list(range(n)),
        "missing or duplicate participant",
    )
    following = {}
    for r in batch:
        i = r["client"]
        u = roster[i]
        require(
            (r["unum"], r["side"], r["seq"], r["epoch"], r["decision"], r["source_cycle"])
            == (u, 1, seq, epoch, decision, cycles[i]),
            "stale or misidentified reply",
        )
        expected = [13] if seq < 0 else hfo_live.act(n, u, decision, config["still"])
        lag = config["late"] if u == 11 and decision in (10, 32, 64, 83) else 0
        require(r["command"] == expected and r["lag_ms"] == lag, "script changed")
        stamps = [r[k] for k in ("dispatch_ns", "begin_ns", "issued_ns", "returned_ns", "ns")]
        require(
            stamps == sorted(stamps) and stamps[1] - stamps[0] >= lag * 1_000_000,
            "invalid dispatch window",
        )
        require(r["cycle"] > cycles[i], "cycle did not advance")
        if not config["asynchronous"]:
            require(r["cycle"] == cycles[i] + 1 + 3 * bool(r["status"]), "bad synchronous duration")
        following[i] = r["cycle"]
    if not config["asynchronous"]:
        require(len(set(following.values())) == 1, "synchronous skew")
    require(
        len({r["status"] for r in batch}) == 1 and batch[0]["status"] in (0, 4),
        "unexpected trial results",
    )
    return following


def public(path, params, port):
    cfg = settings(params)
    events = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
    start, *rows, end = events
    n = cfg["n"]
    order = list(range(n))[::-1] if cfg["reverse"] else list(range(n))
    require(
        start["kind"] == "start"
        and start["order"] == order
        and start["port"] == port
        and all(
            start[k] == cfg[k]
            for k in ("n", "steps", "seed", "asynchronous", "trace", "still", "withhold", "late")
        ),
        "plan mismatch",
    )
    require(
        ("--no-sync" in start["args"]) == start["asynchronous"]
        and {"--deterministic", "--fullstate"} <= set(start["args"]),
        "wrong server mode",
    )
    require(end["kind"] == "exit" and set(end["clients"]) == set(map(str, order)), "missing exit")
    require(
        end["server"] in (0, 1) and "Saving Results Complete" in (path / "server.out").read_text(),
        "unclean launcher shutdown",
    )
    timeout_ms = None
    if start["withhold"]:
        h, fail = rows[-2:]
        require(
            (h["kind"], h["seq"], h["unum"], fail["kind"], fail["type"])
            == ("withhold", 4, 11, "failure", "TimeoutError")
            and "client barrier" in fail["error"],
            "wrong failure",
        )
        timeout_ms = (fail["ns"] - h["ns"]) / 1e6
        require(timeout_ms >= 350, "premature watchdog")
        rows = rows[:-2]
    else:
        require(all(c == 0 for c in end["clients"].values()), "client crashed")
    joins, rows = rows[:n], rows[n:]
    roster = {r["client"]: r["unum"] for r in joins}
    require(
        sorted(roster) == list(range(n))
        and sorted(roster.values()) == hfo_live.ROSTERS[n]
        and all(
            r["kind"] == "connect" and r["teammates"] == n - 1 and r["opponents"] == 0
            for r in joins
        ),
        "unexpected handshake",
    )
    for r in joins + rows:
        require(r["side"] == 1 and r["unum"] == roster[r["client"]], "roster changed")
        hfo_view.frame(r, [u for u in sorted(roster.values()) if u != r["unum"]])
    cycles = {r["client"]: r["cycle"] for r in joins}
    warm = 2 if cfg["asynchronous"] else 2 - min(cycles.values())
    count = 4 if cfg["withhold"] else cfg["steps"]
    require(0 <= warm <= 2 and len(rows) == n * (count + warm), "wrong decision count")
    epoch = decision = skew = 0
    durations = []
    for j, seq in enumerate(range(-warm, count)):
        batch = rows[j * n : (j + 1) * n]
        require(
            all(r["kind"] == ("warmup" if seq < 0 else "step") for r in batch), "unexpected event"
        )
        if j:
            require(
                min(r["dispatch_ns"] for r in batch)
                >= max(r["ns"] for r in rows[(j - 1) * n : j * n]),
                "issued before preceding joint response",
            )
        if seq == 0 and not cfg["asynchronous"]:
            require(set(cycles.values()) == {2}, "unmatched start")
        if seq >= 0:
            skew += len(set(cycles.values())) > 1
            durations.append(
                (max(r["ns"] for r in batch) - min(r["dispatch_ns"] for r in batch)) / 1e6
            )
        cycles = check_joint(batch, roster, cycles, seq, epoch, decision, cfg)
        if batch[0]["status"]:
            require(seq >= 0, "terminal warmup")
            epoch += 1
            decision = 0
        elif seq >= 0:
            decision += 1
    steps = rows[warm * n :]
    trajectory = sorted(
        (
            r["seq"],
            r["epoch"],
            r["side"],
            r["unum"],
            r["source_cycle"],
            r["cycle"],
            r["command"],
            r["status"],
            r["digest"],
        )
        for r in steps
    )
    return (
        start,
        rows,
        steps,
        {
            "mapping": " ".join(str(roster[i]) for i in range(n)),
            "joint": count,
            "actions": len(steps),
            "terminals": epoch,
            "skew": skew,
            "stalls": sum(r["lag_ms"] > 0 for r in steps),
            "median_ms": round(statistics.median(durations), 4),
            "p95_ms": round(sorted(durations)[math.ceil(0.95 * count) - 1], 4),
            "max_ms": round(max(durations), 4),
            "over40": sum(t > 40 for t in durations),
            "watchdog_ms": timeout_ms,
            "trajectory": hashlib.sha256(
                json.dumps(trajectory, separators=(",", ":")).encode()
            ).hexdigest(),
        },
    )


def packets(lines):
    """Process the server's serialized parse windows, including startup messages."""
    current = None
    result = defaultdict(list)
    for line in lines:
        if not line.startswith("FM "):
            continue
        f = line.rstrip().split(" ", 8)
        ns, cycle, side, u = map(int, f[2:6])
        if f[1] == "rx":
            require(current is None, "missing parser result")
            current = {
                "received_ns": ns,
                "receipt": cycle,
                "side": side,
                "unum": u,
                "wire": f[8],
                "done": False,
            }
            continue
        require(
            current is not None
            and (cycle, side, u) == (current["receipt"], current["side"], current["unum"])
            and ns >= current["received_ns"],
            "unmatched server event",
        )
        if f[1] == "done":
            require(not current["done"], "duplicate done")
            current["done"] = True
            continue
        require(
            f[1] == "parsed" and current["done"] == ("(done)" in current["wire"]),
            "missing done barrier",
        )
        if current["wire"].startswith(("(dash ", "(turn ")):
            busy, dash, turn = map(int, f[6:])
            accepted = dash + turn
            require(
                busy in (0, 1)
                and (dash, turn) in ((0, 0), (1, 0), (0, 1))
                and (not dash or current["wire"].startswith("(dash "))
                and (not turn or current["wire"].startswith("(turn ")),
                "bad body counter",
            )
            result[(side, u)].append(
                {**current, "busy": busy, "accepted": accepted, "parsed_ns": ns}
            )
        current = None
    require(current is None, "incomplete parse")
    return result


def link_player(file, rows, commands, sync):
    native = hfo_view.native_events(file)
    stamps, events = native
    enters = [e for e in events if e.kind == "enter"]
    require(len(enters) == len(rows) + 3 * sum(bool(r["status"]) for r in rows), "wrong step count")
    start = enters[0].ns
    sends = [
        s.strip().split(" ", 3) for s in file.read_text().splitlines() if s.startswith("FM tx ")
    ]
    sends = [s for s in sends if int(s[2]) >= start]
    receipts = [p for p in commands if p["received_ns"] >= start]
    # A high-level action can produce a different primitive in each cycle.
    # Match the full librcsc datagram, including neck and view commands.
    linked = {}
    for e, s, p in zip(enters, sends, receipts, strict=True):
        tx = int(s[2])
        require(
            e.ns <= tx <= p["received_ns"] and p["wire"] == s[3] and p["done"] == sync,
            "command or receipt mismatch",
        )
        require(p["unum"] == e.unum and p["side"] == 1, "wrong receiver")
        linked[e.ns] = {**p, "sent_ns": tx}
    result = []
    for r in rows:
        info = hfo_view.transition(r, r["source_cycle"], native, set())
        call = events[bisect_left(stamps, r["issued_ns"]) : bisect_right(stamps, r["returned_ns"])]
        for i, e in enumerate(call):
            if e.kind != "enter":
                continue
            p = linked[e.ns]
            seen = call[i + 1]
            require(e.ready == seen.ready == 1 and p["sent_ns"] <= seen.ns, "unready or late send")
            if sync:
                require(
                    e.cycle == p["receipt"]
                    and p["accepted"] == 1
                    and seen.cycle == seen.update == e.cycle + 1
                    and p["parsed_ns"] <= seen.ns,
                    "synchronous acceptance mismatch",
                )
        if r["kind"] == "step":
            p = linked[call[0].ns]
            result.append(
                {
                    "seq": r["seq"],
                    "epoch": r["epoch"],
                    "unum": r["unum"],
                    "lag_ms": r["lag_ms"],
                    "source": r["source_cycle"],
                    "receipt": p["receipt"],
                    "observed": info["observed"],
                    "returned": r["cycle"],
                    "status": r["status"],
                    "refresh": len(info["noops"]),
                    "busy": p["busy"],
                    "accepted": p["accepted"],
                    "done": int(p["done"]),
                    "received_after_return": int(p["received_ns"] > r["returned_ns"]),
                    "wire": p["wire"],
                }
            )
    return result


def timing(path, start, rows):
    if not start["trace"] or start["withhold"]:
        return []
    with (path / "server.err").open() as f:
        by_player = packets(f)
    records = []
    for i in range(start["n"]):
        player = [r for r in rows if r["client"] == i]
        records.extend(
            link_player(
                path / f"client-{i}.err",
                player,
                by_player[1, player[0]["unum"]],
                not start["asynchronous"],
            )
        )
    return sorted(records, key=lambda p: (p["seq"], p["unum"]))


def table(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    for row in records:
        w.writerow(
            {
                k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v
                for k, v in row.items()
            }
        )
    return buf.getvalue()


def audit(root, build=None):
    from scripts.hfo_identity import analyse

    plan = read(root / "plan.json")
    require(read(root / "manifest.json") == hfo_study.manifest(root), "evidence manifest changed")
    require(
        plan["matrix"] == hfo_study.matrix() and plan["sources"] == hfo_study.sources(),
        "matrix or source mismatch",
    )
    recipe = read(root / "build.json")
    hfo_study.check_recipe(recipe)
    if build is not None:
        hfo_study.verify_build(build)
        require(recipe == read(build / "build.json"), "different binary receipt")
    sessions, swaps, actions = [], [], []
    reference = {}
    for i, (name, params) in enumerate(hfo_study.matrix().items()):
        path = root / name
        try:
            start, rows, steps, counts = public(path, params, plan["port"] + i * 4)
            stats, changes = analyse(steps)
            stream = timing(path, start, rows)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        paired = None
        if name.startswith("cross-"):
            reference[start["seed"]] = counts["trajectory"]
        elif name.startswith(("reverse-", "quiet-", "late-", "repeat-")):
            paired = int(counts["trajectory"] == reference[start["seed"]])
        swaps.extend({"run": name, **s} for s in changes)
        actions.extend({"run": name, **s} for s in stream)
        if start["withhold"]:
            # Two clients may submit, but their joint decision must never be committed.
            with (path / "server.err").open() as f:
                server = packets(f)
            last = steps[-1]["cycle"]
            submitted = sorted(
                u
                for (side, u), items in server.items()
                for p in items
                if side == 1 and p["receipt"] == last and p["done"]
            )
            require(
                submitted == [7, 8]
                and all(p["receipt"] <= last for items in server.values() for p in items),
                "lost-client control mismatch",
            )
        sessions.append(
            dict(
                run=name,
                seed=start["seed"],
                **counts,
                matched=paired,
                **stats,
                traced=len(stream),
                accepted=sum(p["accepted"] for p in stream) if stream else None,
                busy=sum(p["busy"] for p in stream) if stream else None,
                off_cycle=sum(p["source"] != p["receipt"] for p in stream) if stream else None,
                after_return=sum(p["received_after_return"] for p in stream) if stream else None,
                refreshes=sum(p["refresh"] for p in stream) if stream else None,
            )
        )
    return {
        "hfo.csv": table(sessions),
        "hfo-swaps.csv": table(swaps),
        "hfo-timing.csv": table(actions),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--build-root", type=Path, help="check against these exact local binaries too"
    )
    parser.add_argument("--write", type=Path, help="write new tables here instead of comparing")
    parser.add_argument("--compare", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    tables = audit(args.root, args.build_root)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        if args.write:
            (args.write / name).write_bytes(data.encode())
        else:
            require((args.compare / name).read_bytes() == data.encode(), f"{name} differs")
        print(name, len(data.splitlines()) - 1, "records")


if __name__ == "__main__":
    main()
