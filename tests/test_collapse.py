"""Paired exploration controls and mask-aware greedy diagnostics."""

import numpy as np
import pytest

from scripts import collapse


def test_retired_and_padded_actions_are_excluded():
    task = collapse.probe.Task(agents=2, horizon=3)
    row = np.zeros(1, dtype=task.dtype())[0]
    row["valid"][:2] = True
    row["alive"][0] = True
    row["alive"][1, 1] = True
    row["arrived"][0, 0] = True
    row["action"][0] = [2, 0]
    row["action"][1, 1] = 3
    row["blocked"][1, 1] = True
    case = collapse.outcome(row)
    result = collapse.score([case])
    assert result["actions"] == [1, 0, 1, 1, 0]
    assert result["arrivals"] == 1 and result["decisions"] == 3
    for key in ("wait_fraction", "blocked_fraction", "move_fraction"):
        assert result[key] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="active-decision"):
        collapse.score([{**case, "decisions": 4}])


def test_control_must_match_even_when_intervention_changes_outcomes():
    event = {
        "step": 513,
        "ids": [450, 514],
        "loss": 0.2,
        "consumed": "baseline",
        "abs_td": 0.1,
        "grad_norm": 0.4,
        "train_ticks": 12720,
        "sampled_ticks": 42,
    }
    collapse.check_update(event, event, "control")
    for change in ({"loss": 0.3}, {"consumed": "changed"}, {"sampled_ticks": 40}):
        altered = {**event, **change}
        collapse.check_update(altered, event, "explore")
        with pytest.raises(ValueError, match="diverged"):
            collapse.check_update(altered, event, "control")
    with pytest.raises(ValueError, match="diverged"):
        collapse.check_update({**event, "ids": [514, 450]}, event, "explore")


def test_no_test_scenarios_and_no_training_seed_overlap():
    for split, start in collapse.GROUPS.values():
        assert split in ("train", "val")
        assert start + collapse.N < 10_000
        assert not (set(range(start, start + collapse.N)) & set(range(2000, 3000)))
