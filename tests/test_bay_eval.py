"""Score real simulator tapes and audit batched trace, timing and radio alignment."""

import json
from dataclasses import replace

import pytest
import torch

from scripts import bay_cases, bay_eval, conflicts

POCKET = next(c for c in conflicts.fixtures() if c.id == "pocket-r0")
WITNESS = POCKET.witness
IDLE = (0, 0, 0, 0)


def score(actions):
    return bay_eval.score(POCKET, conflicts.replay(POCKET, actions))


@pytest.mark.parametrize("blocked,wall", [(1, True), (4, False)])
def test_entry_on_first_pair_block_is_late_even_when_everyone_finishes(blocked, wall):
    # A enters while B pushes into a wall or D's occupied starting square.
    # B then resumes the route one tick late. A stays in the pocket one extra tick.
    s = score(((1, blocked, 3, 4), (0, 3, 0, 0), *WITNESS[1:]))
    assert s["entry_tick"] == s["first_block"] == s["tick_one"] == 1
    assert s["pass_tick"] == 4 and s["team"] == s["pair"] == 1
    assert s["early"] == s["early_team"] == s["pass_before_block"] == s["clean"] == 0
    assert s["pair_blocks"] == 1 and s["wall_blocks"] == int(wall)
    assert s["first_traffic_block"] == (None if wall else 1)
    assert s["before_traffic_team"] == int(wall)


def test_blocked_commands_can_mimic_waiting_at_the_same_positions():
    moves = (WITNESS[0], (1, 3, 0, 0), (1, 3, 0, 0), *WITNESS[3:])
    replay = conflicts.replay(POCKET, moves)
    assert replay["positions"] == conflicts.replay(POCKET, WITNESS)["positions"]
    s = bay_eval.score(POCKET, replay)
    assert s["team"] == s["early_team"] == s["held_with_block"] == 1
    assert s["wall_blocks"] == s["pair_blocks"] == s["first_block"] == 2
    assert s["any_wait"] == s["explicit_hold"] == s["clean"] == s["early_pass_team"] == 0
    assert s["first_traffic_block"] is None
    with pytest.raises(ValueError, match="inconsistent"):
        bay_eval.score(POCKET, {**replay, "pair_blocked": 0})


def test_passing_on_first_block_fails_the_stricter_check():
    # B moves through the mouth on tick 3. A simultaneously tries to exit into B.
    on_pass = score((*WITNESS[:2], (2, 3, 0, 0), *WITNESS[3:]))
    assert on_pass["pass_tick"] == on_pass["first_block"] == on_pass["first_traffic_block"] == 3
    assert on_pass["explicit_hold"] == on_pass["held_with_block"] == on_pass["early_team"] == 1
    assert on_pass["pass_before_block"] == on_pass["early_pass_team"] == 0
    # A hits a wall one tick after B clears the mouth. Passage still qualifies.
    later = score((*WITNESS[:3], (1, 0, 0, 0), *WITNESS[3:]))
    assert later["pass_tick"] == 3 and later["first_block"] == 4
    assert later["early_pass_team"] == later["pass_before_block"] == 1
    assert later["clean"] == 0


def test_b_can_yield_and_a_can_be_the_one_to_pass():
    tape = (
        (0, 3, 3, 4),
        (3, 0, 0, 0),
        (0, 3, 0, 0),
        (0, 1, 0, 0),
        (4, 0, 0, 0),
        (4, 0, 0, 0),
        (4, 2, 0, 0),
        (4, 3, 0, 0),
        (4, 3, 0, 0),
        (4, 3, 0, 0),
    )
    s = score(tape)
    # A reaches the mouth at tick 5. Longitudinal order is tied until tick 6.
    assert s["entry_tick"] == 4 and s["pass_tick"] == 6
    assert s["early_pass_team"] == s["team_clean"] == s["explicit_hold"] == 1
    assert s["held_with_block"] == s["tick_one"] == 0


def test_reaching_beyond_the_junction_without_swapping_order_is_not_passage():
    tape = ((0, 3, 3, 4), (3, 0, 0, 0), (3, 3, 0, 0), (3, 3, 0, 0)) + (IDLE,) * 20
    s = score(tape)
    assert s["pass_tick"] is None and s["entry_tick"] is None
    assert s["any_wait"] == 1 and s["explicit_hold"] == s["pass_before_block"] == 0
    corrupt = {**conflicts.replay(POCKET, tape), "team_success": True}
    with pytest.raises(ValueError, match="impossible"):
        bay_eval.score(POCKET, corrupt)


def test_timeout_keeps_events_separate_from_completion():
    # B reaches its goal, A never leaves the pocket.
    s = score((*WITNESS[:3], (0, 3, 0, 0), (0, 3, 0, 0), *((IDLE,) * 19)))
    assert s["pass_before_block"] == s["early"] == 1
    assert s["first_block"] is None
    assert s["team"] == s["clean"] == s["early_team"] == s["early_pass_team"] == 0


def test_helper_failures_affect_team_metrics_independently():
    # C pushes into a wall at first, then finishes one tick late.
    s = score(((1, 3, 1, 4), (0, 3, 3, 0), *WITNESS[2:]))
    assert s["early_pass_team"] == s["clean"] == 1
    assert s["team_clean"] == s["pair_blocks"] == 0
    # On the crossing, C can stay at its start throughout without impeding A or B.
    crossing = conflicts.fixtures()[0]
    tape = [(a, b, 0, d) for a, b, _, d in crossing.witness] + [IDLE] * 19
    s = bay_eval.score(crossing, conflicts.replay(crossing, tape))
    assert s["pair"] == 1 and s["team"] == s["clean"] == 0
    assert "entry_tick" not in s and "pass_tick" not in s


class BatchTapes:
    """Issue scripted moves, retaining the actual inputs seen by the policy."""

    def __init__(self, cases):
        self.cases = cases
        self.signals = []
        self.expected = [[5] * 4 for _ in cases]

    def tick(self, obs, prev, hidden):
        t = len(self.signals)
        assert prev.tolist() == self.expected
        assert hidden is None if t == 0 else hidden.item() == t
        self.signals.append(obs[..., -1].tolist())
        self.expected = [list(c.witness[t] if t < len(c.witness) else IDLE) for c in self.cases]
        actions = torch.tensor(self.expected)
        return torch.nn.functional.one_hot(actions, 5).float(), torch.tensor(t + 1)


def heading(xy, goal):
    r, c = [max(-2, min(2, b - a)) for a, b in zip(xy, goal, strict=True)]
    if abs(r) >= abs(c):
        return (1 if r > 0 else -1, 0)
    return (0, 1 if c > 0 else -1)


def radio_at(case, positions):
    """Independent check from pre-action positions and active agents' destinations."""
    live = {
        i: heading(p, g)
        for i, (p, g) in enumerate(zip(positions, case.goals, strict=True))
        if tuple(p) != g
    }
    bits = 2 * len(live) if len(live) > 1 else 0
    flags = [0] * 4
    for i, (r, c) in live.items():
        x, y = positions[i]
        for j, other in live.items():
            if other == (-r, -c) and positions[j] in ([x + r, y + c], [x + 2 * r, y + 2 * c]):
                flags[i] = 1
    return bits, flags


def test_mixed_batch_keeps_final_timeout_message_and_omits_padding():
    collision = ((4, 3, 3, 4),) + ((4, 3, 0, 0),) * 23
    blocked = replace(POCKET, id="contested", witness=collision)
    cases = (blocked, POCKET)
    jam, clear = bay_eval.trials(BatchTapes(cases), True, cases=cases)
    assert jam["trace"] == conflicts.replay(blocked, collision)
    assert jam["stats"]["pair_blocks"] == 48 and jam["stats"]["wall_blocks"] == 0
    assert jam["stats"]["any_wait"] == jam["stats"]["team"] == 0
    assert jam["bits"] == 8 + 23 * 4
    assert len(jam["received"]) == 24 and jam["received"][-1] == [1, 1, 0, 0]
    assert len(clear["received"]) == 9 and clear["bits"] == 8 + 4 * 4
    assert clear["received"][0] == [1, 1, 0, 0]
    assert clear["received"][1] == [0, 0, 0, 0]


@pytest.mark.parametrize("radio", [True, False])
def test_trials_preserve_all_56_raw_tapes_and_pre_action_channels(radio):
    cases = conflicts.fixtures() + bay_cases.fixtures()
    actor = BatchTapes(cases)
    items = json.loads(json.dumps(bay_eval.trials(actor, radio), allow_nan=False))
    assert len(items) == 56
    assert len(actor.signals) == max(len(c.witness) for c in cases)
    placements = {p.family: p for p in bay_cases.PLACEMENTS}
    for j, (case, item) in enumerate(zip(cases, items, strict=True)):
        assert item["id"] == case.id and item["family"] == case.family
        reference = conflicts.replay(case, case.witness)
        assert item["trace"] == reference
        s = item["stats"]
        assert s["clean"] == s["team_clean"] == s["pair"] == s["team"] == 1
        assert s["first_block"] is s["first_traffic_block"] is None
        if case.family in placements:
            p = placements[case.family]
            entry = 2 + abs(p.starts[0] - p.bay_column)
            assert s["entry_tick"] == entry
            assert s["pass_tick"] == entry + p.starts[1] - p.bay_column + 1
            assert s["early_team"] == s["early_pass_team"] == s["explicit_hold"] == 1
            assert s["held_with_block"] == s["tick_one"] == 0
        states = reference["positions"][:-1]
        sent, received = zip(*(radio_at(case, frame) for frame in states), strict=True)
        assert item["bits"] == (sum(sent) if radio else 0)
        assert item["received"] == (list(received) if radio else [])
        observed = [frame[j] for frame in actor.signals[: len(states)]]
        assert observed == (list(received) if radio else [[0] * 4] * len(states))
    totals = bay_eval.summary(items)
    assert set(totals) == set(bay_eval.FAMILIES)
    for family, row in totals.items():
        assert row["n"] == row["team"] == row["team_clean"] == 8
        assert row["bits"] == sum(item["bits"] for item in items if item["family"] == family)
        assert "pass_tick" not in row and "first_block" not in row
