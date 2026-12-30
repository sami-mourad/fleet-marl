"""Test information separation and the deterministic resource admission checks."""

from itertools import product

import pytest

from scripts import guard


def test_unknown_ignores_remote_and_local_load_changes():
    state = guard.lab.initial("announced")
    costs = {str(k): 0.5 for k in (1, 2, 4, 8)}
    expected = guard.select("unknown", state, [85, 11, 9], costs)
    assert expected["config"] == [2, 1]
    assert all(not f["admitted"] for f in expected["forecasts"] if f["config"][1] > 1)
    for values in product((85, 400), (0, 11), (0, 9)):
        assert guard.select("unknown", state, values, costs) == expected
        assert guard.hint("local", values) == [85, 11, values[2]]


def test_local_setting_can_restrict_delivery_without_current_sender_knowledge():
    state = guard.lab.initial("announced")
    costs = {str(k): 0.5 for k in (1, 2, 4, 8)}
    assert guard.select("local", state, [200, 0, 0], costs)["config"] == [4, 1]
    assert guard.select("local", state, [200, 0, 9], costs)["config"] == [2, 1]
    with pytest.raises(ValueError, match="No configuration"):
        guard.select("local", state, [200, 0, 0], {str(k): 50 for k in (1, 2, 4, 8)})


def test_envelope_rejects_unsupported_fixture():
    assert all(guard.bounded(load) for load in guard.TRACE)
    assert not guard.bounded([84.99, 0, 0])
    assert not guard.bounded([85, 11.001, 0])
    assert not guard.bounded([85, 11, 9.001])


def test_slot_exclusion_and_inflight_payload_bound():
    row = {
        "config": [8, 2],
        "deliveries": [
            {"submit_ns": 2, "ack_ns": 9, "slot": 1, "depth": 2},
            {"submit_ns": 1, "ack_ns": 8, "slot": 0, "depth": 1},
            {"submit_ns": 8, "ack_ns": 10, "slot": 0, "depth": 2},
        ],
    }
    observed = guard.resources(row)
    assert observed == {"peak_calls": 2, "peak_payload_bytes": guard.SLOT_BYTES // 2}
    row["deliveries"][-1]["submit_ns"] = 7
    with pytest.raises(ValueError, match="Premature"):
        guard.resources(row)
    row["deliveries"][-1].update(submit_ns=8, depth=1)
    with pytest.raises(ValueError, match="outstanding"):
        guard.resources(row)
    row["config"] = [8, 8]
    with pytest.raises(ValueError, match="credit depth"):
        guard.resources(row)
