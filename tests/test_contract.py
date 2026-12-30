"""Scenario, timing and reporting gates independent of the distributed backends."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fleetbench import profile, records, study
from fleetbench.collector import audit, collect_batch
from fleetbench.learner import Learner
from fleetbench.world import Task, collect, validate


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_controls_match_saved_episode_hashes():
    from diagnose_teacher import assess
    from verify import pilot

    root = Path(__file__).resolve().parents[1] / "results" / "m0"
    checks = records.read(root / "scripted.json")
    assert pilot()["cases"] == checks["cases"]
    assert [assess(i) for i in range(3)] == records.read(root / "teacher_diagnostic.json")


def test_batch_preserves_independent_epsilons_and_resets():
    task = Task(agents=1, stage=0)
    actor = Learner(task, 7).actor
    specs = [(i, 50 + i, 1) for i in range(4)]
    batch, times = collect_batch(task, actor, specs, 0.7)
    audit(task, batch, specs)
    alone = np.array([collect(task, actor, spec, "qmix", 0.7)[0] for spec in specs])
    assert batch.tobytes() == alone.tobytes()
    assert len(times["forward_ns"]) == batch["valid"].sum(1).max()
    assert len(times["step_ns"]) == batch["valid"].sum()


def test_reject_bad_data_including_plausible_observations():
    t = Task(agents=1, stage=0)
    specs = [(0, 7, 0)]
    rows, _ = collect_batch(t, None, specs, 0, teacher=True)
    n = int(rows["valid"].sum())
    assert 0 < n < t.horizon
    for field, index, value in [
        ("state", (0, 0, 0), 1),
        ("action", (0, n, 0), 1),
        ("bits", (0, 1), 1),
        ("state", (0, 0, -1), np.nan),
        ("obs", (0, n + 1, 0, 0), 1),
        ("obs", (0, 0, 0, 0), 2),
        ("action", (0, 0, 0), 0),
        ("timeout", (0, n - 1), True),
    ]:
        bad = rows.copy()
        bad[field][index] = value
        with pytest.raises(ValueError):
            validate(t, bad, specs, "train")
    # A finite, in-range observation requires the independent simulation check.
    bad = rows.copy()
    bad["obs"][0, 0, 0, 0] = 1 - bad["obs"][0, 0, 0, 0]
    with pytest.raises(ValueError, match="reproduce"):
        audit(t, bad, specs)
    with pytest.raises(ValueError, match="duplicate"):
        validate(t, rows.repeat(2), specs * 2)
    short = Task(agents=1, stage=0, horizon=n)
    terminal, _ = collect_batch(short, None, specs, 0, teacher=True)
    assert terminal["terminal"][0, -1] and terminal["timeout"][0, -1]
    audit(short, terminal, specs)


def test_command_and_mode_boundaries():
    for kwargs in ({"comm": "unknown"}, {"radius": 0}, {"horizon": True}, {"stage": 3}):
        with pytest.raises(ValueError):
            Task(**kwargs)
    for eps in (np.nan, 1.01, -0.01):
        with pytest.raises(ValueError):
            collect_batch(Task(), None, [(0, 7, 0)], eps, teacher=True)
    with pytest.raises(ValueError):
        collect(Task(), None, (0, 7, 0), "unknown", 0)
    with pytest.raises(ValueError):
        collect_batch(Task(), None, [(1, -1, 0)], 0, teacher=True)


def test_action_fault_changes_actual_update():
    task = Task()
    rows = study.corpus(task, 8, 8)
    before = study.digest(rows)
    control = study.negative(task, 8, rows)
    assert control["clean"]["actor"] != control["perturbed"]["actor"]
    assert control["clean"]["loss"] != control["perturbed"]["loss"]
    assert before == study.digest(rows)


def test_unpaired_work_is_never_published():
    reference = {"arm": "L", "seed": 1, "consumer": "learner", "rate": 2, "work": "ok"}
    faster = {**reference, "arm": "P", "rate": 10}
    result = study.compare([reference, faster])
    assert result["learner"]["P/L"]["median"] == 5
    with pytest.raises(ValueError, match="work mismatch"):
        study.compare([reference, {**faster, "work": "changed"}])
    with pytest.raises(ValueError, match="incomplete"):
        study.compare([reference, faster, {**faster, "seed": 2}])


def test_run_is_write_once_and_modified_file_fails(tmp_path):
    out = tmp_path / "pilot"
    with records.recording(out, Task()):
        study.run(out, Task(), 7, ["L"], 1, 4, 1, 2, 1, "cpu", 1)
    assert records.verify(out)["source_matches"]
    with pytest.raises(FileExistsError), records.recording(out, Task()):
        pytest.fail()
    (out / "events.jsonl").write_text("{}")
    with pytest.raises(ValueError):
        records.verify(out)
    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError), records.recording(failed, Task()):
        raise RuntimeError("interrupted")
    assert json.loads((failed / "failure.json").read_text())["error"] == "RuntimeError"
    assert not (failed / "manifest.json").exists()


def test_profile_guardrails_and_no_silent_accelerator_fallback(tmp_path, monkeypatch):
    task = Task()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        profile.resolve("cuda")
    summary = profile.run(
        tmp_path,
        task,
        1,
        study.corpus(task, 1, 4),
        profile.resolve("cpu"),
        [1, 4],
        3,
        1000,
        0.001,
        False,
    )
    assert summary["largest_observed_fit"] is None
    assert summary["candidates"][0]["warm_ms"]["n"] == 3
