"""Build an offline replay of a three-client HFO identity and reset trace."""

import argparse
import hashlib
import json
import struct
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.hfo_roster import INVALID, roster_view


class Event(NamedTuple):
    ns: int
    unum: int
    depth: int
    cycle: int
    update: int
    action: int
    status: int
    ready: int
    kind: str


def native_events(path):
    events = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.split()
            if fields[:1] == ["FM"] and fields[1] in ("enter", "observed", "leave"):
                events.append(Event(*map(int, fields[2:10]), fields[1]))
    stamps = [e.ns for e in events]
    if stamps != sorted(stamps):
        raise ValueError(f"nonmonotone native trace in {path}")
    return stamps, events


def done_markers(path):
    markers = set()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.split()
            if fields[:2] == ["FM", "done"] and fields[4] == "1":
                markers.add((int(fields[3]), int(fields[5])))
    return markers


def transition(row, previous, native, markers):
    """Join the public step to the client trace within that Python call's clock window."""
    stamps, events = native
    a = bisect_left(stamps, row["issued_ns"])
    b = bisect_right(stamps, row["returned_ns"])
    call = events[a:b]
    status, u = row["status"], row["unum"]
    inner = [("enter", 1), ("observed", 1), ("leave", 1)]
    expected = [("enter", 0), ("observed", 0)]
    if status:
        expected.extend(inner * 3)
    expected.append(("leave", 0))
    if (
        [(e.kind, e.depth) for e in call] != expected
        or any(e.unum != u for e in call)
        or call[0].cycle != previous
        or call[0].action != row["command"][0]
        or call[1].status != status
        or call[-1].cycle != row["cycle"]
        or call[-1].status != status
    ):
        raise ValueError(f"native call mismatch for player {u} at step {row['seq']}")
    observed = cycle = call[1].cycle
    noops = []
    for i in range(2, len(call) - 1, 3):
        enter, seen, leave = call[i : i + 3]
        if (
            enter.action != 13
            or enter.cycle != cycle
            or seen.status != 0
            or not cycle < seen.cycle == leave.cycle
        ):
            raise ValueError(f"invalid nested NOOP for player {u}")
        noops.append([cycle, seen.cycle])
        cycle = seen.cycle
    if observed <= previous or cycle != row["cycle"]:
        raise ValueError("inconsistent cycle accounting")
    return {
        "observed": observed,
        "noops": noops,
        "done": [e.cycle for e in call if e.kind == "enter" and (e.cycle, u) in markers],
    }


def xy(values):
    return None if INVALID in values else values


def frame(row, peers):
    """Retain absence explicitly. A teammate's own observation never fills a missing slot."""
    view = roster_view(row["obs"], peers)
    blob = struct.pack(f"<{len(view.raw)}f", *view.raw)
    if (
        hashlib.sha256(blob).hexdigest() != row["digest"]
        or list(view.raw_ids) != row["raw_ids"]
        or list(view.ids) != row["ids"]
        or list(view.source_slots) != row["source_slots"]
    ):
        raise ValueError(f"observation or roster mismatch at cycle {row['cycle']}")
    start = 10 + 3 * len(peers)
    return {
        "cycle": row["cycle"],
        "self": xy(view.raw[:2]),
        "ball": xy(view.raw[3:5]),
        "raw_ids": view.raw_ids,
        "ids": view.ids,
        "source_slots": view.source_slots,
        "players": [xy(view.canonical[i : i + 2]) for i in range(start, start + 3 * len(peers), 3)],
    }


def dataset(root):
    with (root / "events.jsonl").open(encoding="utf-8") as stream:
        events = list(map(json.loads, stream))
    start = events[0]
    if start["kind"] != "start" or start["n"] != 3 or not start["trace"]:
        raise ValueError("expected a traced run with three offensive clients")
    records = defaultdict(list)
    for row in events:
        if row["kind"] in ("connect", "warmup", "step"):
            records[row["client"]].append(row)
    if set(records) != {0, 1, 2}:
        raise ValueError("incomplete client set")
    owners = {}
    for client, rows in records.items():
        registration = rows[0]
        u = registration["unum"]
        if (
            registration["kind"] != "connect"
            or registration["teammates"] != 2
            or registration["opponents"] != 0
            or u in owners
            or any(r["side"] != 1 or r["unum"] != u for r in rows)
        ):
            raise ValueError(f"unexpected registration or identity for client {client}")
        owners[u] = client
    roster = sorted(owners)
    markers = done_markers(root / "server.err")
    views = {}
    for u in roster:
        client = owners[u]
        peers = [n for n in roster if n != u]
        native = native_events(root / f"client-{client}.err")
        initial, *rows = records[client]
        while rows and rows[0]["kind"] == "warmup":
            initial = rows.pop(0)
        if len(rows) != start["steps"]:
            raise ValueError(f"incomplete steps for client {client}")
        frames = [dict(frame(initial, peers), kind=initial["kind"])]
        epoch = decision = 0
        for seq, row in enumerate(rows):
            previous = frames[-1]["cycle"]
            if (
                row["kind"] != "step"
                or (row["seq"], row["epoch"], row["decision"]) != (seq, epoch, decision)
                or row.get("source_cycle", previous) != previous
                or row["status"] not in range(5)
            ):
                raise ValueError(f"invalid step sequence for client {client}")
            call = transition(row, previous, native, markers)
            frames.append(
                {
                    **frame(row, peers),
                    **call,
                    "kind": "step",
                    "seq": seq,
                    "epoch": epoch,
                    "decision": decision,
                    "command": row["command"],
                    "status": row["status"],
                }
            )
            decision += 1
            if row["status"]:
                epoch += 1
                decision = 0
        views[u] = frames
    return {"seed": start["seed"], "roster": roster, "owners": owners, "views": views}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("/*TRACE*/") != 1:
        raise ValueError("expected a single data block")
    payload = json.dumps(dataset(args.run), separators=(",", ":"), allow_nan=False)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(template.replace("/*TRACE*/", payload.replace("<", r"\u003c")))


if __name__ == "__main__":
    main()
