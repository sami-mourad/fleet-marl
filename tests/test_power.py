"""Synthetic telemetry only. Tests never contact a real GPU."""

import json
import subprocess
import threading

import pytest

from scripts import power

NS = 10**9


def sample(t, w):
    return {
        "begin_ns": int(t * NS) - 10,
        "mid_ns": int(t * NS),
        "end_ns": int(t * NS) + 10,
        "watts": w,
        "error": None if w is not None else "timeout",
    }


def test_trapezoids_exclude_gaps_failed_queries_and_endpoints():
    samples = [
        sample(0, 91),
        sample(1, 10),
        sample(3, 30),
        sample(5, None),
        sample(7, 100),
        sample(12, 20),
        sample(13, 40),
        sample(14, 30),
    ]
    result = power.summarize(samples, 0, 14 * NS)
    assert result["energy_proxy_j"] == 70
    assert result["covered_s"] == 3
    assert result["mean_power_w"] == pytest.approx(70 / 3)
    assert result["coverage_fraction"] == pytest.approx(3 / 14)
    assert result["gap_count"] == 1
    assert result["errors"] == {"timeout": 1}
    assert result["status"] == "partial"


@pytest.mark.parametrize(
    ("output", "error"),
    [
        ("", "no_device"),
        ("GPU-one, 5\nGPU-two, 6", "multiple_devices"),
        ("GPU-one, [N/A]", "unsupported_or_invalid_power"),
        ("GPU-one, -8", "invalid_power"),
        ("GPU-one, nan", "invalid_power"),
        ("GPU-one, inf", "invalid_power"),
        ("bad, 10", "invalid_device_record"),
        ("GPU-one, 12.5", None),
    ],
)
def test_power_query_output(monkeypatch, output, error):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: output)
    _, watts, observed = power._query()
    assert observed == error
    assert watts == (None if error else 12.5)


def test_unsupported_or_sparse_does_not_impute_zero():
    for readings in ([], [sample(1, 10)], [sample(1, None), sample(2, 3)]):
        result = power.summarize(readings, 0, 3 * NS)
        assert result["status"] == "unknown"
        assert result["energy_proxy_j"] is result["mean_power_w"] is None


def test_disabled_preserves_failure_and_never_runs_a_command(tmp_path, monkeypatch):
    monkeypatch.setattr(power, "_query", lambda: pytest.fail("unexpected GPU poll"))
    path = tmp_path / "power.json"
    with pytest.raises(TimeoutError), power.PowerMeter(path, enabled=False):
        raise TimeoutError("test")
    result = json.loads(path.read_text())
    assert result["workload_error"] == "TimeoutError"
    assert result["reason"] == "disabled"
    assert result["energy_proxy_j"] is None


def test_missing_tool_is_recorded_without_failing_work(tmp_path, monkeypatch):
    called = threading.Event()

    def missing(*args, **kwargs):
        called.set()
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "check_output", missing)
    path = tmp_path / "power.json"
    with power.PowerMeter(path, enabled=True):
        assert called.wait(2)
    result = json.loads(path.read_text())
    assert result["reason"] == "missing_nvidia_smi"
    assert result["energy_proxy_j"] is None


def test_device_change_invalidates_full_series(monkeypatch, tmp_path):
    samples = iter([("GPU-a", 10, None), ("GPU-a", 20, None), ("GPU-b", 100, None)])
    monkeypatch.setattr(power, "_query", lambda: next(samples))
    meter = power.PowerMeter(tmp_path / "power.json", enabled=True)
    monkeypatch.setattr(meter._stop, "wait", lambda seconds: None)
    with meter:
        meter._thread.join(timeout=1)
    result = json.loads(meter.path.read_text())
    assert result["energy_proxy_j"] is None and result["reason"] == "device_changed"
    assert "GPU-" not in meter.path.read_text()


def test_query_timeout_is_a_gap(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi", 1)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    assert power._query() == (None, None, "timeout")
