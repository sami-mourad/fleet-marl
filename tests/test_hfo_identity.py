"""Regression tests for the observer-local, in-game identity audit."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import hfo_identity, hfo_live
from scripts.hfo_roster import INVALID, roster_view

FIXTURE = Path(__file__).resolve().parents[1] / "controls/hfo/identity-example.json"


def recorded():
    return [
        hfo_live.annotate(dict(r, side=1, status=0, epoch=0), hfo_live.ROSTERS[3])
        for r in json.loads(FIXTURE.read_text())
    ]


def test_live_pair_and_independent_observer_histories():
    a, b = recorded()
    other = a["obs"].copy()
    other[21] = 7
    c = hfo_live.annotate(dict(a, obs=other, unum=8), hfo_live.ROSTERS[3])
    d = dict(c, cycle=19)
    for events in ([a, c, b, d], [c, a, d, b]):
        counts, swaps = hfo_identity.analyse(events)
        assert counts["eligible"] == 2
        assert counts["visible_frames"] == 4
        assert counts["swaps"] == len(swaps) == 1
        assert counts["distance_disagreements"] == counts["canonical_swaps"] == 0
        event = swaps[0]
        assert (event["unum"], event["prev_cycle"], event["cycle"]) == (7, 18, 19)
        assert event["prev_raw_ids"] == [11, 8] and event["raw_ids"] == event["ids"] == [8, 11]
        assert event["prev_distances_m"] == pytest.approx([11.49115, 11.56617], abs=1e-5)
        assert event["distances_m"] == pytest.approx([10.63013, 10.90838], abs=1e-5)
        assert event["apparent_m"] == pytest.approx(20.61138, abs=1e-5)
        assert event["player_m"] == pytest.approx({"8": 0, "11": 1}, abs=2e-5)


@pytest.mark.parametrize("n", [1, 2])
def test_only_comparable_sessions_are_measured(n):
    roster = hfo_live.ROSTERS[n]
    event = hfo_live.annotate(
        {"unum": roster[0], "side": 1, "obs": [INVALID] * (12 + 6 * (n - 1))}, roster
    )
    counts, swaps = hfo_identity.analyse([event, event])
    assert not any(counts.values()) and swaps == []


@pytest.mark.parametrize(
    ("change", "metric"),
    [
        ({"cycle": 20}, "cycle_gaps"),
        ({"cycle": 18}, "cycle_gaps"),
        ({"epoch": 1}, "epoch_changes"),
        ({"status": 4}, "terminal_pairs"),
    ],
)
def test_skip_discontinuous_pairs(change, metric):
    a, b = recorded()
    counts, swaps = hfo_identity.analyse([a, {**b, **change}])
    assert not swaps and counts["eligible"] == 0 and counts[metric] == 1


def test_terminal_and_hidden_rows_break_history():
    a, b = recorded()
    hidden = a["obs"].copy()
    for i in [11, 13, 15, 19, 20, 21]:
        hidden[i] = INVALID
    missed = hfo_live.annotate(dict(a, obs=hidden, cycle=19), hfo_live.ROSTERS[3])
    counts, swaps = hfo_identity.analyse([a, missed, dict(b, cycle=20)])
    assert counts["visible_frames"] == 2 and counts["invisible_pairs"] == 2
    assert counts["eligible"] == 0 and not swaps
    counts, swaps = hfo_identity.analyse([dict(a, status=4), b])
    assert counts["terminal_pairs"] == 1 and not swaps


def test_distance_rank_detects_wrong_order_and_tolerates_ties():
    a, b = recorded()
    bad = a["obs"].copy()
    bad[16:18] = bad[19:21]
    tie = dict(a, obs=bad)
    counts, _ = hfo_identity.analyse([tie, b])
    assert counts["distance_ties"] == 1 and counts["distance_disagreements"] == 0
    reversed_rank = a["obs"].copy()
    reversed_rank[16:18], reversed_rank[19:21] = reversed_rank[19:21], reversed_rank[16:18]
    counts, _ = hfo_identity.analyse([dict(a, obs=reversed_rank), b])
    assert counts["distance_disagreements"] == 1 and counts["visible_frames"] == 2


def test_group_checks_detect_corruption_when_number_fields_are_still_correct(monkeypatch):
    a, b = recorded()
    with pytest.raises(ValueError, match="annotation"):
        hfo_identity.analyse([dict(a, raw_ids=b["raw_ids"]), b])

    def corrupt(obs, peers):
        view = roster_view(obs, peers)
        state = list(view.canonical)
        state[10], state[11] = state[11], state[10]
        return replace(view, canonical=tuple(state))

    monkeypatch.setattr(hfo_identity, "roster_view", corrupt)
    with pytest.raises(ValueError, match="permutation"):
        hfo_identity.analyse([a, b])
