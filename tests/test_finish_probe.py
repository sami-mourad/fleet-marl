import numpy as np
import pytest
import torch

from fleetbench.learner import GAMMA, Learner
from fleetbench.world import Task
from scripts import (
    ablation_report,
    center,
    consistent_discount,
    finish_probe,
    mixer_effect,
    stability,
)


@pytest.fixture(scope="module")
def probe():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    t = Task(horizon=1)
    starts = finish_probe.starts(t, 20)
    try:
        yield t, starts, finish_probe.pairs(t, starts)
    finally:
        torch.set_num_threads(previous)


def test_wait_finish_gap_and_mixer_partition(probe):
    t, starts, rows = probe
    learner = Learner(t, 8)
    before = learner.digest()
    tests = finish_probe.compare(t, learner, starts, rows)
    partition = mixer_effect.partition(t, learner, rows)
    assert learner.digest() == before
    assert np.allclose([r["reward_gap"] for r in tests], 0.25 + 0.125 * GAMMA)
    assert np.allclose(
        np.sum(list(partition.values()), axis=0), [r["bootstrap_gap"] for r in tests]
    )
    assert all(r["target_gap"] == r["reward_gap"] + r["bootstrap_gap"] for r in tests)
    assert np.all(rows[0]["state"][:, 0] == rows[1]["state"][:, 0])


@pytest.mark.parametrize("factor", [1.0, 0.5, 0])
def test_shaping_coefficient_affects_finish_gap(probe, factor):
    t, _, rows = probe
    gamma = factor * GAMMA
    w, f = [consistent_discount.adjusted(t, r, gamma) for r in rows]
    assert np.allclose(f["reward"] - w["reward"], 0.25 + gamma * 0.125)


def test_myopic_update_ignores_delayed_values(probe):
    t, _, rows = probe
    a, b = Learner(t, 7), Learner(t, 7)
    with torch.no_grad():
        for p in b.target.parameters():
            p.zero_()
    assert stability.update(a, rows[1], "immediate") == stability.update(b, rows[1], "immediate")
    assert not a.target["mixer"]._forward_hooks


def test_centered_action_order_is_unchanged():
    q = torch.tensor([[-3.0, 5.0, 0.0, 1.0, 2.0], [8.0, -5.0, 1.0, 1.0, 0.0]])
    result = center.center(None, None, q)
    assert torch.equal(q.argmax(-1), result.argmax(-1))
    torch.testing.assert_close(result.mean(-1), torch.zeros(2))
    torch.testing.assert_close(result, center.center(None, None, q + 45))


def test_audit_requires_ordered_validation_outcomes():
    data = [{"seed": n, "arrivals": 4, "csr": 1} for n in range(1000, 1100)]
    assert ablation_report.scores(data, "val") == (100, 400)
    with pytest.raises(ValueError, match="unpaired"):
        ablation_report.scores(data[::-1], "val")
    with pytest.raises(ValueError, match="invalid"):
        ablation_report.scores([*data[:-1], dict(data[-1], csr=0)], "val")


def test_paired_summary_and_figure_match_committed_data():
    import json
    from xml.etree import ElementTree

    from scripts import collapse_plot

    folder = collapse_plot.ROOT / "results"
    report = json.loads((folder / "ablation.json").read_text())
    for row in report["paired"].values():
        assert row["bootstrap_gap"] == pytest.approx(
            row["gate"] + row["state"] + row["peers"], abs=1e-6
        )
        assert row["reward_gap"] + row["bootstrap_gap"] == pytest.approx(row["target_gap"])
        assert row["target_prefers_wait"] == sum(s["target_prefers_wait"] for s in row["by_seed"])
    data = collapse_plot.render(report)
    assert data == (folder / "collapse.svg").read_text()
    ElementTree.fromstring(data)
