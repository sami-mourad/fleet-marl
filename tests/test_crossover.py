"""Crossover balancing, paired metrics and integrity checks."""

import copy
from collections import Counter
from itertools import pairwise

import pytest

from scripts import crossover


def test_randomized_balancing_within_complete_block():
    sequence = crossover.design([13, 14, 15, 16, 17])
    assert sequence == crossover.design([13, 14, 15, 16, 17])
    orders = [b["order"] for b in sequence]
    assert all(set(o) == set(crossover.MODES) for o in orders)
    for position in zip(*orders[:4]):
        assert set(position) == set(crossover.MODES)
    transitions = Counter(t for o in orders[:4] for t in pairwise(o))
    assert len(transitions) == 12 and set(transitions.values()) == {1}


def fixture():
    rows = []
    for seed in range(3):
        for mode, (_, k, overlap) in crossover.MODES.items():
            rows.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "work": {"trace": str(seed)},
                    "ticks_per_s": (200 if overlap else 100) * (seed + 1) / k,
                    "delivery_age_ms": {"p95": 39 + seed, "maximum": 50, "n": 8 // k},
                    "p95_within_budget": 39 + seed <= 40,
                    "age_misses": 1,
                    "policy_age_ms": {"p95": 55},
                    "overlap_fraction_of_update": 0.9 if overlap else 0.0,
                }
            )
    return rows


def test_throughput_ratios_and_individual_misses_are_separate():
    summary = crossover.compare(fixture(), [0, 1, 2])
    assert all(c["ratios"] == [2.0] * 3 for c in summary["paired"].values())
    k2 = summary["modes"]["K2_async"]
    assert k2["passed_seeds"] == 2 and k2["worst_p95_ms"] == 41
    assert k2["misses"] == 3 and k2["deliveries"] == 12


def test_unmatched_data_rejects_timing_comparison():
    rows = fixture()
    changed = copy.deepcopy(rows)
    changed[0]["work"]["trace"] = "different samples"
    with pytest.raises(ValueError, match="consumed work"):
        crossover.compare(changed, [0, 1, 2])
    for invalid in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError, match="Incomplete"):
            crossover.compare(invalid, [0, 1, 2])
