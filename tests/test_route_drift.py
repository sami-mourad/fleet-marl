"""Synthetic action histories and live-decision denominators."""

import pytest
import torch

from scripts.diagnose_team import route
from scripts.route_drift import MODES, HistoryProbe, action_counts, period, summarize


def test_history_interventions_keep_observation_and_separate_inputs():
    class Echo:
        def tick(self, obs, prev, hidden):
            return obs, prev, hidden

    obs, prev, hidden = torch.ones(2, 76), torch.tensor([0, 2]), torch.randn(2, 32)
    for mode in MODES:
        got, token, state = HistoryProbe(Echo(), mode).tick(obs, prev, hidden)
        assert got is obs
        assert (state is None) == (mode in ("reset_hidden", "reset_both"))
        if mode in ("start_token", "reset_both"):
            assert token.tolist() == [5, 5]
        else:
            assert token is prev
    assert prev.tolist() == [0, 2]
    with pytest.raises(ValueError):
        HistoryProbe(Echo(), "unknown")


def test_period_requires_three_full_nonconstant_repetitions():
    a, b, c, d = [0, 0], [0, 1], [1, 1], [1, 0]
    assert period([a] * 25) == 0
    assert period([a, b] * 3) == 0
    assert period([a, b] * 3 + [a]) == 2
    assert period([a, b, c, d] * 3 + [a]) == 4
    assert period([a, b] * 3 + [a, a]) == 0


def test_physical_reversal_and_intended_move_distinguish_peer_block():
    a, b, c = [0, 0], [0, 1], [0, 2]
    r = route(
        1, 0, c, [a, b, a, b, b, c], [4, 3, 4, 4, 4], ["move", "move", "move", "occupied", "move"]
    )
    counts = action_counts(r, 0, 24)
    assert counts["toward"] == 3 and counts["intended_toward"] == 4
    assert counts["reverse"] == 2 and counts["after_move"] == 3
    assert counts["one_away"] == 3 and counts["goal_attempt"] == 2
    assert counts["arrived"] == 1 and counts["active"] == 5
    assert counts["gain"] == 2
    summary = summarize([r])
    assert summary["windows"]["late"]["active"] == 0
    assert summary["windows"]["all"]["active"] == 5
    assert summary["windows"]["first"]["gain"] == 1


def test_finish_override_only_changes_adjacent_targets_even_when_occupied():
    from scripts.finish_override import Finish

    class Wait:
        def tick(self, obs, prev, hidden):
            return torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]).expand(*prev.shape, 5), hidden

    obs = torch.zeros(6, 76)
    obs[range(6), [57, 67, 61, 63, 64, 56]] = 1
    obs[0, 32] = 1
    h = torch.randn(6, 32)
    q, after = Finish(Wait()).tick(obs, torch.full((6,), 5), h)
    assert q.argmax(-1).tolist() == [1, 2, 3, 4, 0, 0]
    assert after is h
