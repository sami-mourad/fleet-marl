"""Admission, information timing, accounting and replay integrity."""

from collections import defaultdict

import pytest

from scripts import latency

LOCAL_MS = {str(k): 1 for k in (1, 2, 4, 8)}


def test_declared_link_drop_bypasses_dwell_but_unannounced_drop_is_hidden():
    prior = {"config": [8, 2], "pending": None, "miss": False}
    trace = [[400, 0, 9], [85, 9, 1]]
    current = latency.decide("announced", prior, trace, 1, LOCAL_MS)
    stale = latency.decide("stale", prior, trace, 1, LOCAL_MS)
    assert current["config"] == [4, 1]
    assert stale["config"] == [8, 2]
    assert stale == latency.decide("stale", prior, [trace[0], [40, 0, 0]], 1, LOCAL_MS)
    assert current["reason"] == "incumbent outside envelope"
    assert all(r["admitted"] == (r["age_estimate_ms"] <= 40) for r in current["forecasts"])


def test_guarded_dwell_and_reverse_after_violation():
    hint = [400, 0, 9]
    state = latency.initial("announced")
    first = latency.guarded(state, hint, LOCAL_MS)
    assert first["config"] == [4, 1] and first["pending"] == [8, 2]
    state["pending"] = first["pending"]
    second = latency.guarded(state, hint, LOCAL_MS)
    assert second["config"] == [8, 2]
    new = latency.observe("announced", state, second, {"age_ms": {"p95": 40.001}})
    lower = latency.guarded(new["next_state"], hint, LOCAL_MS)
    assert lower["config"] == [8, 1]
    assert lower["reason"] == "backoff after miss"


def test_unserviceable_load_is_rejected_before_dispatch():
    with pytest.raises(ValueError, match="No configuration"):
        latency.guarded(latency.initial("announced"), [100, 37, 0], LOCAL_MS)


def test_randomized_policy_order_keeps_paired_ids():
    jobs = list(latency.schedule(41))
    assert list(latency.schedule(41)) == jobs
    assert list(latency.schedule(42)) != jobs
    grouped = defaultdict(list)
    for name, index, policy, ids, cal in jobs:
        if cal:
            continue
        grouped[name, index].append((policy, ids))
    assert len(grouped) == 24
    for group in grouped.values():
        assert sorted(p for p, _ in group) == sorted(latency.POLICIES)
        assert len({tuple(ids) for _, ids in group}) == 1


def test_single_delivery_miss_can_coexist_with_passing_window_p95():
    ages = [40.0] * 31 + [52.0]
    record = {
        "deliveries": [{"age_ms": x, "k": 1} for x in ages],
        "measurement": {"age_ms": latency.adaptive._tails(ages)},
        "config": [1, 1],
        "elapsed_ms": 1000,
        "total_ms": 1001,
    }
    stats = latency.aggregate([record], 99)
    assert stats["passed"] and not stats["failed_windows"]
    assert stats["max_age_ms"] == 52 and stats["misses"] == 1
    assert stats["total_ms"] == 1100
    assert stats["episodes_per_s"] == pytest.approx(32 / 1.1)


def test_audit_rejects_reordered_work_and_modified_clocks():
    data = latency.study.corpus(latency.TASK, seed=41)
    config = [8, 1]
    ids = list(range(32))
    deliveries = []
    for start in range(0, 32, 8):
        deliveries.append(
            {
                "arm": "PS",
                "offset": start,
                "k": 8,
                "q": 1,
                "nbytes": 8 * latency.BYTES,
                "sender_ms": 0,
                "eligibility_ms": 0,
                "age_ms": 1,
                "submit_ns": start * 1_000_000,
                "ack_ns": (start + 1) * 1_000_000,
                "digest": latency.study.digest(data[start : start + 8]),
                "queue_ms": 0.1,
                "post_service_ms": 0.3,
                "wait_ms": 0.2,
                "service_ms": 0.4,
                "packing_ms": 0.2,
            }
        )
    row = {
        "ids": ids,
        "config": config,
        "digest": latency.study.digest(data[ids]),
        "checked_ms": 30,
        "elapsed_ms": 31,
        "total_ms": 32,
        "deliveries": deliveries,
        "measurement": latency.adaptive._measure(deliveries, 30, 32),
    }
    load = (None, 0, 0)
    latency.audit_trial(row, data, ids, config, load)
    with pytest.raises(ValueError, match="Plan"):
        latency.audit_trial(row, data, ids[::-1], config, load)
    row["deliveries"][2]["ack_ns"] += 1
    with pytest.raises(ValueError, match="Delivery"):
        latency.audit_trial(row, data, ids, config, load)
