"""Make forced waits visible even if an executed trajectory is indistinguishable."""

from copy import deepcopy

import pytest

from scripts import conflicts, wall_cases, wall_eval, wall_report


def test_raw_intent_and_effective_clean_yields_are_separate():
    case = wall_cases.fixtures()[0]
    trace = conflicts.replay(case, case.witness)
    requests = deepcopy(trace["actions"])
    natural = wall_eval.score(case, trace, requests, "wait")
    assert natural["yield_clean"] == natural["unaided"] == natural["clean_native_hold"] == 1
    t = natural["pass_tick"] - 1
    assert tuple(trace["positions"][t][0]) == case.pocket and requests[t][0] == 0
    requests[t][0] = 1  # The north wall of this canonical pocket.
    for mode in ("mask", "wait"):
        filtered = wall_eval.score(case, trace, requests, mode)
        assert filtered["yield_clean"] == filtered["all_clean_yield"] == 1
        assert filtered["unaided"] == filtered["clean_native_hold"] == 0
        assert filtered["assisted_holds"] == filtered["interventions"] == 1
    with pytest.raises(ValueError, match="intervention"):
        wall_eval.score(case, trace, requests, "raw")
    requests[t][0] = 2  # The mouth is open. It may be occupied by a peer.
    for mode in ("wait", "mask"):
        with pytest.raises(ValueError, match="intervention"):
            wall_eval.score(case, trace, requests, mode)


def test_held_out_rule_cannot_overwrite_retired_commands():
    case = wall_cases.fixtures()[0]
    trace = conflicts.replay(case, case.witness)
    requests = deepcopy(trace["actions"])
    requests[2][2] = 1
    with pytest.raises(ValueError, match="intervention"):
        wall_eval.score(case, trace, requests, "wait")


def test_paired_changes_have_positive_gains_and_preserve_losses():
    cells = {cell for comparison in wall_report.COMPARISONS for cell in comparison}
    results = {
        k: {group: [{"team": int(y)} for y in (1, 0, 1, 0)] for group in wall_report.GROUPS}
        for k in cells
    }
    results["mask/mask"]["fresh"] = [{"team": y} for y in (0, 1, 1, 1)]
    rows = wall_report.paired(16, results)
    contrast = next(
        r
        for r in rows
        if r["reference"] == "raw/raw" and r["alternative"] == "mask/mask" and r["group"] == "fresh"
    )
    assert (contrast["n"], contrast["gains"], contrast["losses"], contrast["delta"]) == (4, 2, 1, 1)


def test_logged_plan_rejects_wrong_replay_and_scenario():
    expected = [([5, 7], 26, None)]
    event = {
        "step": 1,
        "ids": [5, 7],
        "scenario": 26,
        "case": None,
        "bits": 0,
        "policy": "x",
        "epsilon": 0.9,
        "train_ticks": 374,
        "greedy_walls": 2,
        "decisions": 52,
        "sampled_ticks": 140,
        "loss": 0.02,
        "grad_norm": 1.0,
        "abs_td": 0.2,
    }
    wall_report.check_events([event], expected)
    for bad in ({"ids": [5, 8]}, {"case": "practice-0"}, {"scenario": 27}, {"loss": float("nan")}):
        with pytest.raises(ValueError, match="update"):
            wall_report.check_events([{**event, **bad}], expected)
