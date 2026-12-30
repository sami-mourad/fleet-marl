"""Handoff, wall-command and pocket-passage checks using the actual simulator."""

import pytest
import torch

from scripts import bay_prefix as bay
from scripts import conflicts

POCKET = next(c for c in conflicts.fixtures() if c.id == "pocket-r0")


class Scripted:
    """Record the previous command and check that recurrent history never resets."""

    def __init__(self, tape):
        self.tape = tape
        self.seen = []

    def tick(self, local, prev, hidden):
        t = len(self.seen)
        assert local.shape == (1, 4, 76)
        assert hidden.item() == t if t else hidden is None
        self.seen.append(prev[0].tolist())
        q = torch.zeros(1, 4, 5)
        q[0, torch.arange(4), list(self.tape[t])] = 1
        return q, torch.tensor(t + 1)


def test_enter_keeps_peers_and_executed_history_including_blocked_moves():
    # A proposes a straight move, then two wall moves while B passes.
    tape = list(POCKET.witness)
    tape[:3] = [(4, 3, 3, 4), (1, 3, 0, 0), (1, 3, 0, 0)]
    actor = Scripted(tape)
    result = bay.rollout(POCKET, actor, "enter")
    trace = result["trace"]
    assert trace["team_success"] and result["b_pass_tick"] == 3
    assert result["shelter"] == ["wall", "wall"]
    assert trace["actions"][0] == [1, 3, 3, 4]
    assert trace["actions"][1:] == [list(a) for a in tape[1:]]
    assert actor.seen == [[5] * 4, *trace["actions"][:-1]]
    assert result["rank"] == 3 and result["margin"] == -1


@pytest.mark.parametrize("arm", ["hold", "clear"])
def test_three_tick_handoff_respects_scope_and_releases_control(arm):
    tape = [(0, 0, 0, 0)] * conflicts.TASK.horizon
    actor = Scripted(tape)
    result = bay.rollout(POCKET, actor, arm)
    trace = result["trace"]
    assert actor.seen == [[5] * 4, *trace["actions"][:-1]]
    assert all(a == [0] * 4 for a in trace["actions"][3:])
    if arm == "clear":
        assert result["outcome"] == "no_exit"
        assert trace["actions"][:3] == [list(a) for a in POCKET.witness[:3]]
        assert result["b_pass_tick"] == 3
    else:
        assert result["outcome"] == "no_pass"
        assert trace["actions"][:3] == [[1, 0, 0, 0], [0] * 4, [0] * 4]
        assert result["b_pass_tick"] is None


def test_beyond_junction_is_not_passing_if_a_retreated_down_corridor():
    tape = [[0, 3, 3, 4], [3, 0, 0, 0], [3, 3, 0, 0], [3, 3, 0, 0]] + [[0] * 4] * 20
    trace = conflicts.replay(POCKET, tape)
    assert trace["positions"][4][1] == [4, 2]
    assert bay.timing(POCKET, trace)["b_pass_tick"] is None
