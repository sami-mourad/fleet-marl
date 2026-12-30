"""Pre-M2 resource, shaping, continuation and dispatch contracts."""

import ast
from argparse import Namespace

import nbformat
import numpy as np
import pytest
import torch

from fleetbench import records
from fleetbench.collector import collect_batch
from fleetbench.learner import GAMMA
from fleetbench.world import Task
from scripts import budget, deploy, extract, navigation, session
from scripts import qmix_probe as probe


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_pinned_snapshot_and_table_mapping():
    ref = records.read(records.ROOT / "benchmarks/pogema.json")
    assert ref["pdf_sha256"] == extract.PDF_SHA
    assert budget.candidates(ref)[0] == ("recipe", 32, 256, 0.001)
    synthetic = [
        (
            "Hyperparameter IQL QPLEX QMIX VDN Batch Size 2 3 4 5 "
            "Learning Rate 0.1 0.2 0.3 0.4 RNN Size 10 20 30 40 Table 9: PyMARL2"
        ),
        "approximately 8 × 9 with 4 agents Follower vectorized observation Mazes",
        "for 1 million environment steps average of 3 GPU hours",
    ]
    r = extract.parse(synthetic)
    assert (r["batch"], r["learning_rate"], r["rnn"]) == (4, 0.3, 30)
    with pytest.raises(ValueError):
        extract.parse(["broken", *synthetic[1:]])


def test_admission_rounds_down_and_rejects_unknown_headroom():
    d = Task().dtype().itemsize
    plan = budget.transport_plan(d, 85, 11, 9, 2, 4)
    assert plan["largest_model_fit"] == 2
    assert plan["choices"][2]["estimated_ms"] == pytest.approx(26 + 8 * d * 4 / 85000)
    assert budget.transport_plan(d, 1, 11, 9, 2, 4)["largest_model_fit"] is None
    with pytest.raises(ValueError):
        budget.transport_plan(d, float("nan"), 11, 9, 2, 4)
    entry = {
        "batch": 16,
        "init_ms": 10,
        "cold_ms": 55,
        "single_ms": 20,
        "device": "cuda",
        "cuda_peak_bytes": None,
        "update_ms": {"p95": 12},
        "wave_ms": {"p95": 20},
    }
    assert not budget.forecast(entry, 60, 2048)["admit"]
    entry["cuda_peak_bytes"] = 2**20
    assert not budget.forecast(entry, 5, 2048)["admit"]
    f = budget.forecast(entry, 60, 2048)
    assert f["admit"] and f["max_updates_by_clock_rounded_to_wave"] % 4 == 0


def test_potential_telescopes_at_success_and_timeout_and_preserves_replay():
    t = Task()
    rows, _ = collect_batch(t, None, [(i, i + 18, 0) for i in range(24)], 0, teacher=True)
    assert rows["terminal"].any() and rows["timeout"].any()
    original = rows.tobytes()
    shaped = probe.train_batch(t, rows, "progress")
    phi = probe.potential(t, rows)
    assert rows.tobytes() == original
    for i, r in enumerate(rows):
        n = int(r["valid"].sum())
        bonus = shaped[i]["reward"] - r["reward"]
        assert np.all(bonus[n:] == 0)
        assert (bonus * GAMMA ** np.arange(t.horizon)).sum() == pytest.approx(
            GAMMA**n * phi[i, n] - phi[i, 0], abs=1e-5
        )
        if r["terminal"].any():
            assert phi[i, n] == 0
        else:
            assert phi[i, n] < 0


def test_wide_actor_replay():
    t = Task()
    model = probe.make_learner(t, 17, "cpu", "recipe").actor
    obs = torch.rand(2, 7, 4, t.features)
    acts = torch.randint(5, (2, 6, 4))
    h = None
    values = []
    for i in range(7):
        prev = acts[:, i - 1] if i else torch.full((2, 4), 5)
        q, h = model.tick(obs[:, i], prev, h)
        values.append(q)
    torch.testing.assert_close(torch.stack(values, 1), model(obs, acts))


def test_progress_resumption_matches_weights_and_work(tmp_path):
    def run(name, steps, resume=None, batch=16):
        out = tmp_path / name
        out.mkdir()
        cfg = Namespace(
            out=out,
            steps=steps,
            seed=10,
            arm="progress",
            worlds=4,
            batch=batch,
            eval_n=4,
            diagnose=False,
            save=True,
            resume=resume,
        )
        return probe.run(cfg, Task(), torch.device("cpu"))

    run("first", 4)
    checkpoint = tmp_path / "first" / "checkpoint.pt"
    full = run("full", 8)
    resumed = run("continued", 8, checkpoint)
    for k in ("digest", "ticks", "actor_sha256", "validation"):
        assert full[k] == resumed[k]
    with pytest.raises(ValueError, match="mismatch"):
        run("incompatible", 8, checkpoint, 8)


def test_navigation_export_and_actor_only_inference(tmp_path):
    records.write(tmp_path / "run.json", {"source": records.source_hashes()})
    training = navigation.train(tmp_path, Task(), 10, 4, torch.device("cpu"), True, 5)
    records.write(tmp_path / "manifest.json", {"files": records.artifacts(tmp_path)})
    policy = deploy.load_actor(tmp_path)
    assert training["plan"]["arm"] == "spatial"
    sample = deploy.measure(policy, torch.device("cpu"), [1], 24)["samples"][0]
    assert sample["output_bytes"] == 4 and sample["disagreements_vs_cpu_tape"] == 0
    (tmp_path / "actor.pt").write_bytes(b"altered file")
    with pytest.raises(ValueError, match="modified"):
        deploy.load_actor(tmp_path)
    assert (
        deploy.bracket([{"worlds": 1, "warm_ms": {"p95": 41}}], 40)["largest_passing_prefix"]
        is None
    )


def test_systems_runbook_and_gates(tmp_path):
    book = nbformat.read(records.ROOT / "notebooks/Systems.ipynb", as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and not cell.outputs
    assert 'JOB = "profile"' in book.cells[1].source
    assert session.commands("profile", tmp_path, "cuda", 512, 10) == []
    jobs = session.commands("progress", tmp_path, "cuda", 512, 10)
    assert [j[0] for j in jobs] == ["qmix_probe.py", "deploy.py", "deploy.py"]
    d = {
        "profiles": [
            {
                "arm": "progress",
                "batch": 16,
                "device": "cuda",
                "plan": {"admit": True, "forecast_with_reserve_s": 30},
            }
        ]
    }
    assert not session.permitted("progress", d, "cuda", 42)
    assert session.permitted("progress", d, "cuda", 46)
    with pytest.raises(ValueError):
        session.session(
            tmp_path, tmp_path / "unsupported.zip", device="tpu", job="progress", seconds=180
        )
