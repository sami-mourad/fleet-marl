"""Offline negative controls for joint decisions and actual server counter deltas."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from scripts import hfo_live
from scripts.hfo_report import audit, check_joint, link_player, packets, settings

ROOT = Path(__file__).resolve().parents[1]


def check(batch):
    return check_joint(batch, {0: 7, 1: 11}, {0: 119, 1: 119}, 114, 1, 0, settings({"n": 2}))


def responses():
    return [
        {
            "client": i,
            "unum": u,
            "seq": 114,
            "side": 1,
            "epoch": 1,
            "decision": 0,
            "command": hfo_live.act(2, u, 0, False),
            "source_cycle": 119,
            "cycle": 120,
            "status": 0,
            "lag_ms": 0,
            "dispatch_ns": 22,
            "begin_ns": 23,
            "issued_ns": 24,
            "returned_ns": 44,
            "ns": 45,
        }
        for i, u in enumerate((7, 11))
    ]


def test_reply_order_independent():
    assert check(responses()[::-1]) == {0: 120, 1: 120}


@pytest.mark.parametrize(
    "bad",
    [
        {"client": 1},
        {"epoch": 0},
        {"source_cycle": 115},
        {"unum": 11},
        {"seq": 113},
        {"cycle": 121},
        {"issued_ns": 45},
        {"command": [13]},
    ],
)
def test_stale_or_misrouted_after_reset(bad):
    batch = responses()
    batch[0].update(bad)
    with pytest.raises(ValueError):
        check(batch)


def test_no_partial_joint():
    with pytest.raises(ValueError, match="missing"):
        check(responses()[:1])


def test_receipt_vs_acceptance():
    lines = [
        "FM rx 35 15 1 11 0 1 (dash 100)",
        "FM parsed 36 15 1 11 0 1 0",
        "FM rx 37 15 1 11 0 1 (dash 100)",
        "FM parsed 38 15 1 11 1 0 0",
    ]
    first, second = packets(lines)[1, 11]
    assert first["receipt"] == second["receipt"] == 15
    assert first["accepted"] == 1 and second["busy"] == 1 and second["accepted"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        packets(lines[:-1])


@pytest.mark.parametrize(
    "edit", ["drop", "busy", "cycle", "payload", "unready", "wrong_ack", "native_gap"]
)
def test_sync_wire_join(tmp_path, edit):
    trace = tmp_path / "client.err"
    source = """FM enter 26 7 0 119 119 5 0 1
FM tx 27 (turn 12)(done)
FM observed 42 7 0 120 120 5 0 1
FM leave 43 7 0 120 120 5 0 1
"""
    trace.write_text(source)
    server = [
        "FM rx 30 119 1 7 1 2 (turn 12)(done)",
        "FM done 31 119 1 7 20 21",
        "FM parsed 32 119 1 7 0 0 1",
    ]
    r = {**responses()[0], "kind": "step"}

    def verify():
        return link_player(trace, [r], packets(server)[1, 7], True)

    assert verify()[0]["accepted"] == 1
    if edit == "drop":
        server.clear()
    elif edit == "busy":
        server[-1] = "FM parsed 32 119 1 7 1 0 0"
    elif edit == "cycle":
        server = [s.replace("119", "120") for s in server]
    elif edit == "payload":
        server[0] = server[0].replace("turn 12", "turn 13")
    elif edit == "unready":
        trace.write_text(source.replace("5 0 1", "5 0 0"))
    elif edit == "native_gap":
        trace.write_text(source.split("FM leave")[0])
    else:
        server[1] = server[1].replace("119", "118")
    with pytest.raises(ValueError):
        verify()


def test_bad_evidence_manifest(tmp_path):
    (tmp_path / "plan.json").write_text(json.dumps({}))
    (tmp_path / "manifest.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="manifest"):
        audit(tmp_path)


def archived(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("folder", ["results", "results/hfo-repeat"])
def test_recorded_ordering_regressions(folder):
    # Assertions concern these archived traces only. Fresh async runs can differ.
    base = ROOT / folder
    runs = archived(base / "hfo.csv")
    pairs = [r for r in runs if r["matched"]]
    assert len(pairs) == 10 and all(r["matched"] == "1" for r in pairs)
    cross = [r for r in runs if r["run"].startswith("cross-")]
    assert sum(int(r["eligible"]) for r in cross) == 2070
    assert sum(int(r["swaps"]) for r in cross) == 39
    assert all(r["canonical_swaps"] == r["distance_disagreements"] == "0" for r in runs)
    assert len(runs) == len({r["run"] for r in runs}) == 23
    inversions = Counter(r["run"] for r in archived(base / "hfo-swaps.csv"))
    assert inversions == Counter({r["run"]: int(r["swaps"]) for r in runs})
    sync = [r for r in runs if not r["run"].startswith("async-") and int(r["traced"])]
    assert len(sync) == 13
    assert sum(int(r["traced"]) for r in sync) == 7800
    assert sum(int(r["refreshes"]) for r in sync) == 198
    for r in sync:
        assert r["traced"] == r["actions"] == r["accepted"]
        assert r["busy"] == r["off_cycle"] == r["skew"] == "0"
    control = [r for r in runs if r["run"].startswith("async-") and r["run"].endswith("-0")]
    assert len(control) == 3
    for r in control:
        assert r["traced"] == r["accepted"] == "120"
        assert r["busy"] == r["off_cycle"] == r["stalls"] == "0"
    delayed = {r["run"]: r for r in runs if r["run"].endswith("-180")}
    assert set(delayed) == {f"async-{seed}-180" for seed in (37, 61, 83)}
    assert sum(int(r["off_cycle"]) for r in delayed.values()) == (
        111 if folder == "results" else 110
    )
    assert sum(int(r["accepted"]) for r in delayed.values()) == 357

    # Include every intervention and the same player's next action, even when successful.
    sample = archived(base / "hfo-stalls.csv")
    assert len(sample) == 12
    assert list(sample[0]) == [
        "run",
        "seq",
        "epoch",
        "unum",
        "lag_ms",
        "source",
        "receipt",
        "observed",
        "returned",
        "status",
        "refresh",
        "busy",
        "accepted",
        "done",
        "received_after_return",
    ]
    rows = {(r["run"], int(r["seq"])): r for r in sample}
    assert set(rows) == {(run, i) for run in delayed for i in (10, 11, 32, 33)}
    for run, summary in delayed.items():
        assert summary["traced"] == "120" and summary["stalls"] == "2"
        misses = 0
        for i in (10, 32):
            first, second = rows[run, i], rows[run, i + 1]
            assert first["unum"] == second["unum"] == "11"
            assert first["epoch"] == second["epoch"] == "0"
            assert (first["lag_ms"], second["lag_ms"]) == ("180", "0")
            assert int(first["source"]) < int(first["receipt"])
            assert first["returned"] == second["source"]
            assert first["accepted"] == "1" and first["busy"] == "0"
            same_cycle = first["receipt"] == second["receipt"]
            assert second["busy"] == str(int(same_cycle))
            assert second["accepted"] == str(int(not same_cycle))
            misses += same_cycle
        assert int(summary["busy"]) == misses == 120 - int(summary["accepted"])

    # If explicitly supplied, verify every original action and the exact projection.
    if "FLEET_HFO_TABLES" in os.environ:
        path = Path(os.environ["FLEET_HFO_TABLES"]) / folder / "hfo-timing.csv"
        check_full_tables(archived(path), sample)


def check_full_tables(events, sample):
    assert len(events) == 8520
    assert sample == [
        {key: value for key, value in r.items() if key != "wire"}
        for r in events
        if r["run"].endswith("-180") and r["unum"] == "11" and int(r["seq"]) in (10, 11, 32, 33)
    ]
    sync = [r for r in events if not r["run"].startswith("async-")]
    assert len(sync) == 7800
    assert all(r["done"] == r["accepted"] == "1" and r["source"] == r["receipt"] for r in sync)
    assert all(
        int(r["returned"]) - int(r["source"]) == (4 if r["status"] == "4" else 1) for r in sync
    )
    delayed = [r for r in events if r["run"].endswith("-180")]
    assert len(delayed) == 360
    stalls = [r for r in delayed if r["lag_ms"] == "180"]
    assert len(stalls) == 6 and all(r["accepted"] == "1" for r in stalls)
    missed = [r for r in delayed if r["accepted"] == "0"]
    assert len(missed) == 3
    for r in missed:
        assert r["busy"] == "1"
        assert any(
            s["run"] == r["run"]
            and s["unum"] == r["unum"]
            and int(s["seq"]) + 1 == int(r["seq"])
            and s["receipt"] == r["receipt"]
            for s in stalls
        )
