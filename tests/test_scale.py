"""Admission decisions, watchdog failure boundaries and a real CPU learner probe."""

import ast
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import nbformat
import pytest

from scripts import scale


def _reading(**overrides):
    return {
        "corpus": "same",
        "batch": 16,
        "ticks": [384] * 9,
        "overhead_s": 1,
        "cold_ms": 10,
        "warm_ms": {"p95": 10},
        "warm_ticks_per_s": 38_400,
    } | overrides


def test_cost_of_compilation_can_reverse_warm_speedup():
    gpu = _reading(cold_ms=700, warm_ms={"p95": 5}, warm_ticks_per_s=76_800)
    short = scale.compare(_reading(), gpu, 120)
    assert short["warm_rate_ratio"] == 2 and short["projected_ratio"] < 1
    assert not short["prefer_accelerator"]
    long = scale.compare(_reading(), gpu, 2048)
    assert long["prefer_accelerator"]
    for change in ({"batch": 8}, {"ticks": [1]}, {"corpus": "different"}):
        with pytest.raises(ValueError, match="changed"):
            scale.compare(_reading(), gpu | change, 512)


def test_bounded_options():
    common = ["temp", "--device", "cuda"]
    assert not scale.parse(common).train
    for flags in [
        ["--seconds", "601"],
        ["--seconds", "0"],
        ["--steps", "2049"],
        ["--steps", "9", "--worlds", "4"],
        ["--allow-slower"],
        ["--device", "auto"],
    ]:
        with pytest.raises(SystemExit):
            scale.parse(common + flags)


def test_no_automatic_device_substitution_or_unguarded_extension(monkeypatch):
    args = scale.parse(["temp", "--device", "cuda", "--train"])
    monkeypatch.setattr(scale, "_probe", lambda *args: _reading())
    calls = []

    def train(folder, args, steps, deadline, resume=None):
        calls.append((args.device, steps, resume))
        return {"wall_s": 12}

    monkeypatch.setattr(scale, "_train", train)

    def run(seconds):
        return scale._study(args, {"profiles": {}}, time.monotonic() + seconds)

    assert "CPU preferred" in run(120)
    assert not calls
    args.allow_slower = True
    assert "insufficient" in run(1)
    assert not calls
    assert "pilot saved" in run(30)
    assert calls == [("cuda", 120, None)]
    assert run(120) == "training completed"
    assert calls[-1] == ("cuda", 512, Path("temp/pilot/checkpoint.pt"))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups")
def test_watchdog_stops_only_its_worker():
    command = [sys.executable, "-c", "import time; time.sleep(8)"]
    with pytest.raises(TimeoutError):
        scale.run_until(command, time.monotonic() - 1)
    with pytest.raises(subprocess.TimeoutExpired):
        scale.run_until(command, time.monotonic() + 0.1)


def test_export_preserves_incomplete_logs_and_excludes_uncommitted_weights(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "events.jsonl").write_text("{}\n")
    (runs / "checkpoint.pt").write_bytes(b"unfinished")
    (runs / "checkpoint.partial").write_bytes(b"partial")
    (tmp_path / "private.txt").write_text("not an artifact")
    archive = tmp_path / "record.zip"
    scale.export_runs(runs, archive)
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ["runs/events.jsonl"]
    with pytest.raises(FileExistsError):
        scale.export_runs(runs, archive)


def test_notebook_defaults_and_syntax():
    doc = nbformat.read(scale.ROOT / "notebooks" / "Scale.ipynb", as_version=4)
    nbformat.validate(doc)
    cells = [c for c in doc.cells if c.cell_type == "code"]
    for cell in cells:
        assert not cell.outputs and cell.execution_count is None
        ast.parse(cell.source)
    assert "TRAIN = False" in cells[0].source
    assert "export_runs" in cells[-1].source


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups")
def test_cpu_probe_has_no_training_side_effects(tmp_path):
    directory = tmp_path / "profile"
    args = scale.parse([str(directory), "--device", "cpu", "--seconds", "90"])
    scale.main(args)
    record = json.loads((directory / "scale.json").read_text())
    assert record["status"] == "probe only"
    assert list(record["profiles"]) == ["cpu"]
    assert record["profiles"]["cpu"]["warm_ms"]["n"] == scale.REPEATS
    assert not (directory / "pilot").exists()
    with pytest.raises(FileExistsError):
        scale.main(args)
