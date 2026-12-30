"""Optional single-board power samples. No accelerator imports or training controls."""

import json
import math
import subprocess
import threading
from collections import Counter
from itertools import pairwise
from pathlib import Path
from time import monotonic_ns

POLL_S = 2
MAX_GAP_S = 2 * POLL_S


def _query():
    """Return a private device identity, reported watts and an explicit error code."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,power.draw", "--format=csv,noheader,nounits"],
            timeout=1,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return None, None, "missing_nvidia_smi"
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        return None, None, "query_failed"
    rows = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(rows) != 1:
        return None, None, "multiple_devices" if rows else "no_device"
    parts = [field.strip() for field in rows[0].split(",")]
    if len(parts) != 2 or not parts[0].startswith("GPU-"):
        return None, None, "invalid_device_record"
    device, value = parts
    try:
        watts = float(value)
    except ValueError:
        return device, None, "unsupported_or_invalid_power"
    if not math.isfinite(watts) or watts < 0:
        return device, None, "invalid_power"
    return device, watts, None


def summarize(samples, start_ns, end_ns, unavailable=None):
    """Trapezoids require two adjacent, valid queries fully inside the context."""
    duration = (end_ns - start_ns) / 1e9
    if duration < 0:
        raise ValueError("negative capture interval")
    covered = energy = 0.0
    gaps = 0
    errors = Counter(s["error"] for s in samples if s["error"])
    for a, b in pairwise(samples):
        if (
            a["error"]
            or b["error"]
            or a["begin_ns"] < start_ns
            or b["end_ns"] > end_ns
            or a["end_ns"] > b["begin_ns"]
        ):
            continue
        dt = (b["mid_ns"] - a["mid_ns"]) / 1e9
        if not 0 < dt <= MAX_GAP_S:
            gaps += 1
            continue
        covered += dt
        energy += (a["watts"] + b["watts"]) * 0.5 * dt
    if not math.isfinite(energy):
        unavailable = "out_of_range"
    if unavailable:
        covered = 0.0
    reason = unavailable
    if not covered and not reason:
        reason = next(iter(errors), "no_adjacent_valid_readings")
    return {
        "source": "nvidia-smi power.draw",
        "interval_s": POLL_S,
        "max_gap_s": MAX_GAP_S,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_s": duration,
        "status": "partial" if covered else "unknown",
        "reason": reason,
        "covered_s": covered,
        "coverage_fraction": covered / duration if duration else 0.0,
        "energy_proxy_j": energy if covered else None,
        "mean_power_w": energy / covered if covered else None,
        "gap_count": gaps,
        "errors": dict(errors),
        "samples": samples,
    }


class PowerMeter:
    """Sample in a daemon thread. Always preserve the measured task's exception."""

    def __init__(self, path, *, enabled):
        self.path = Path(path)
        self.enabled = enabled
        self._stop = threading.Event()
        self._samples = []
        self._thread = None
        self._unavailable = None if enabled else "disabled"

    def _poll(self):
        identity = None
        while not self._stop.is_set():
            begin = monotonic_ns()
            device, watts, error = _query()
            end = monotonic_ns()
            if identity is not None and device is not None and device != identity:
                watts, error = None, "device_changed"
            self._samples.append(
                {
                    "begin_ns": begin,
                    "end_ns": end,
                    "mid_ns": (begin + end) // 2,
                    "watts": watts,
                    "error": error,
                }
            )
            if error in {"missing_nvidia_smi", "multiple_devices", "no_device", "device_changed"}:
                self._unavailable = error
                return
            if device:
                identity = device
            # Skip catch-up bursts if the worker was descheduled.
            self._stop.wait(max(0.25, POLL_S - (end - begin) / 1e9))

    def __enter__(self):
        if self.path.exists():
            raise FileExistsError(self.path)
        self._start = monotonic_ns()
        if self.enabled:
            self._thread = threading.Thread(target=self._poll, name="gpu-power", daemon=True)
            try:
                self._thread.start()
            except RuntimeError:
                self._thread = None
                self._unavailable = "sampler_start_failed"
        return self

    def __exit__(self, exc_type, exc, traceback):
        end = monotonic_ns()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.25)
            if self._thread.is_alive():
                self._unavailable = "sampler_stop_timeout"
        result = summarize(self._samples.copy(), self._start, end, self._unavailable)
        result["workload_error"] = exc_type.__name__ if exc_type else None
        try:
            with self.path.open("x", encoding="utf8") as stream:
                json.dump(result, stream, allow_nan=False, indent=2)
        except OSError as err:
            if exc is None:
                raise
            exc.add_note(f"Unable to save power telemetry ({type(err).__name__})")
