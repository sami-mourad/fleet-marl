"""Admission, controller decisions and an end-to-end run with the local transport."""

import json

import numpy as np
import pytest

from fleetbench import adaptive
from fleetbench.collector import collect_batch
from fleetbench.world import Task


def test_grid_reserves_real_pool_and_never_grants_unusable_credits():
    grid = adaptive._grid(workers=2, episodes=64, row_bytes=50, budget=1_600)
    assert grid["reserved_bytes"] == 800
    assert grid["max_q"] == 1
    assert any(r["reason"] == "preallocated pool budget" for r in grid["excluded"])
    assert all(2 * k * q * 50 <= 1600 for k, q in grid["candidates"])
    with pytest.raises(ValueError, match="Insufficient"):
        adaptive._grid(2, 64, 50, 99)
    larger = adaptive._grid(1, 8, 50, 100_000)
    assert [8, 4] not in larger["candidates"]


def test_rule_hysteresis_and_tail_backoff():
    header = {"workers": 1, "grid": adaptive._grid(1, 32, 10, 100_000), "age_ms": 40}
    state = adaptive._initial(header)
    measure = {
        "upstream_ms": 2,
        "downstream_ms": 8,
        "work_ms": 0,
        "age_ms": {"p95": 10},
    }
    first = adaptive._decide("rule", state, measure, header)
    assert first["next_state"] == {"config": [8, 1], "pending": [8, 4]}
    second = adaptive._decide("rule", first["next_state"], measure, header)
    assert second["next_state"] == {"config": [8, 4], "pending": None}
    measure["age_ms"]["p95"] = 45
    backoff = adaptive._decide("rule", second["next_state"], measure, header)
    assert backoff["next_state"]["config"] == [8, 1]
    lower = adaptive._decide("rule", backoff["next_state"], measure, header)
    assert lower["next_state"]["config"] == [4, 1]
    minimum = adaptive._decide("rule", {"config": [1, 1], "pending": None}, measure, header)
    assert minimum["reason"] == "tail violation at minimum"


def test_calibrated_cost_and_latency_guard():
    header = {
        "workers": 1,
        "grid": {"candidates": [[1, 1], [1, 4]]},
        "age_ms": 40,
        "calibration": [
            {
                "profile": 0,
                "config": [1, q],
                "upstream_ms": 1,
                "downstream_ms": 1,
                "age_ms": {"p95": q + 1},
                "ms_per_row": cost,
            }
            for q, cost in [(1, 2), (4, 1)]
        ],
    }
    state = {"config": [1, 1], "pending": None}
    measured = {"upstream_ms": 15, "downstream_ms": 1, "age_ms": {"p95": 16}}
    step = adaptive._decide("tuned", state, measured, header)
    assert step["forecasts"][1]["rejected"] == "age"
    assert step["proposal"] == [1, 1]
    measured["downstream_ms"] = 55
    step = adaptive._decide("tuned", state, measured, header)
    assert step["proposal"] is None and step["next_state"]["config"] == [1, 1]


def test_transport_fit_withholds_one_size():
    samples = [
        {"profile": 0, "config": [k, 1], "age_ms": {"p50": 1 + 2 * k + (k == 4)}}
        for k in [1, 2, 4, 8]
    ]
    fit = adaptive._serial_fit(samples, 10)
    assert fit["withheld_k"] == 4
    assert fit["alpha_ms"] == pytest.approx(1)
    assert fit["effective_payload_bytes_per_s"] == pytest.approx(5000)
    assert fit["error_ms"] == pytest.approx(-1)
    assert "unavailable" in adaptive._serial_fit(samples[:2], 10)


def test_bad_payload_invalidates_study():
    class Mismatched:
        def fetch(self, ids, **kwargs):
            return np.array([1], dtype="u1"), [{}]

    with pytest.raises(ValueError, match="Mismatched"):
        adaptive._trial(Mismatched(), ([0], "incorrect"), [1, 1], [0, 0], 1, None)


def test_local_study_counts_all_costs_and_replays(tmp_path):
    task = Task(horizon=2)
    corpus, _ = collect_batch(task, None, [(i, i, 0) for i in range(8)], 0, teacher=True)
    for kwargs in (
        {"episodes": 9},
        {"windows": 0},
        {"bandwidth_mbps": float("inf")},
        {"bandwidth_mbps": 0.0001},
    ):
        with pytest.raises(ValueError):
            adaptive.run(tmp_path, task, corpus, arm="L", **kwargs)
    summary = adaptive.run(
        tmp_path, task, corpus, arm="L", windows=1, episodes=8, bandwidth_mbps=1_000, age_ms=0.0001
    )
    assert len(summary["delay_sweep"]) == 10
    assert summary["best_offline_fixed"] is None
    for policy, result in summary["policies"].items():
        assert result["episodes"] == 32
        assert (result["calibration_ms"] > 0) == (policy == "tuned")
        assert result["total_ms"] == pytest.approx(
            result["elapsed_ms"] + result["calibration_ms"] + result["decision_ms"]
        )
        assert not result["meets_age_budget"]
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    for i in range(4):
        window = [row for row in events if row.get("window") == i]
        assert len({row["digest"] for row in window}) == 1
        assert all(row["bandwidth_delay_ms"] > 0 for row in window)
    assert adaptive.replay(tmp_path) == 8
    log = tmp_path / "decisions.jsonl"
    records = log.read_text().splitlines()
    log.write_text("\n".join(records[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        adaptive.replay(log)
    last = json.loads(records[-1])
    last["decision"]["next_state"]["config"] = [64, 16]
    records[-1] = json.dumps(last)
    log.write_text("\n".join(records))
    with pytest.raises(ValueError, match="mismatch"):
        adaptive.replay(log)
