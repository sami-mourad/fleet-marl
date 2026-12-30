"""Offline checks of learning-screen aggregation, never opening simulator test cases."""

import pytest

from scripts.screen import aggregate, checked_cases, paired, summary


def case(seed, arrivals=0, ticks=24, decisions=96):
    return {
        "seed": seed,
        "arrivals": arrivals,
        "csr": int(arrivals == 4),
        "ticks": ticks,
        "decisions": decisions,
        "blocked": 0,
    }


def test_capped_cost_includes_failures_and_conditional_makespan_excludes_them():
    failures = [case(1000), case(1001, 1, decisions=75)]
    assert summary(failures)["mean_success_makespan"] is None
    observed = summary(failures + [case(1002, 4, 11, 32)])
    assert observed["teams"] == 1
    assert observed["arrivals"] == 5
    assert observed["mean_success_makespan"] == 11
    assert observed["mean_capped_cost"] == pytest.approx(203 / 3, abs=0.0001)


def test_scenario_order_and_completion_invariants():
    cases = [case(i) for i in range(1000, 1100)]
    assert checked_cases(cases, "val") is cases
    with pytest.raises(ValueError, match="ordered"):
        checked_cases(cases[::-1], "val")
    with pytest.raises(ValueError, match="ordered"):
        checked_cases(cases + cases, "val")
    cases[0]["arrivals"] = 4
    with pytest.raises(ValueError, match="outcome"):
        checked_cases(cases, "val")


def test_paired_counts_use_scenario_alignment():
    first = [case(1, 4), case(2, 2), case(3, 0)]
    second = [case(1, 3), case(2, 1), case(3, 4)]
    assert paired(first, second) == {"teams": [1, 1, 1], "arrivals": [2, 0, 1]}
    with pytest.raises(ValueError, match="unpaired"):
        paired(first, second[::-1])
    with pytest.raises(ValueError, match="unpaired"):
        paired(first, second[:1])


def test_one_fixed_reference_repeats_only_to_align_training_seeds():
    refs = {"val": {"fixed": [case(1, 1), case(2, 3)]}}
    runs = {"actor": [[case(1, 4), case(2, 4)], [case(1, 1), case(2, 0)]]}
    result = aggregate(runs, refs, "val")["actor"]
    assert result["teams_by_seed"] == [2, 0]
    assert result["paired"]["fixed"] == {"teams": [2, 2, 0], "arrivals": [2, 1, 1]}
