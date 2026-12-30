"""Protect pairings and admissions when producing the retirement study."""

import json

import pytest

from scripts import retire_report as report


def event():
    return {
        "step": 1,
        "train_ticks": 100,
        "ids": list(range(16)),
        "scenario": 11,
        "raw": "a",
        "consumed": "b",
        "grad_norm": 0.1,
        "loss": 0.1,
        "abs_td": 0.1,
    }


def test_reject_duplicate_lines_and_mismatched_inputs(tmp_path):
    path = tmp_path / "updates.jsonl"
    path.write_text((json.dumps(event()) + "\n") * 2)
    with pytest.raises(ValueError, match="order"):
        report.compare_updates(report.rows(path), [event()], 0, 1, False)
    for key, value in [
        ("ids", list(reversed(range(16)))),
        ("scenario", 12),
        ("grad_norm", float("inf")),
    ]:
        with pytest.raises(ValueError):
            report.compare_updates([{**event(), key: value}], [event()], 0, 1, False)


def test_live_experience_may_change_but_recorded_experience_must_match():
    for key in ("consumed", "raw"):
        other = {**event(), key: "different"}
        report.compare_updates([other], [event()], 0, 1, False)
        with pytest.raises(ValueError, match=key):
            report.compare_updates([other], [event()], 0, 1, True)


def test_validation_outcomes_have_exact_identity_order_and_team_counts():
    rows = [
        {
            "seed": 1000 + i,
            "ticks": 24,
            "arrivals": 3,
            "decisions": 74,
            "blocked": 5,
            "csr": 0,
            "timeout": 1,
        }
        for i in range(100)
    ]
    assert report.score(rows, "val")["individuals"] == 300
    with pytest.raises(ValueError):
        report.score(rows, "fresh")
    with pytest.raises(ValueError):
        report.score(list(reversed(rows)), "val")
    rows[0]["csr"] = 1
    with pytest.raises(ValueError):
        report.score(rows, "val")
