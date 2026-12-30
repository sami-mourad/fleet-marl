"""Only the original pocket suite and synthetic local views are used in these tests."""

from dataclasses import replace

import pytest
import torch

from fleetbench.world import MOVES
from scripts import conflicts
from scripts.bay_rule import Rule


def _view(*, in_bay=False, peer=None):
    # An eastbound aisle. The extra floor cell forms a single dead-end above it.
    images = torch.zeros(3, 5, 5)
    aisle = 3 if in_bay else 2
    images[0] = 1
    images[0, aisle, :] = 0
    images[0, aisle - 1, 2] = 0
    images[1, 2, 2] = 1
    if peer is not None:
        images[1, aisle, 2 + peer] = 1
    images[2, 2, 4] = 1
    return images


def _sensor(images):
    return torch.cat([images.flatten(-3), images.new_zeros(*images.shape[:-3], 1)], dim=-1)


def test_side_step_hold_and_release_depend_on_local_traffic():
    images = torch.stack(
        [
            _view(),
            _view(peer=2),
            _view(in_bay=True, peer=2),
            _view(in_bay=True, peer=1),
            _view(in_bay=True, peer=0),
            _view(in_bay=True, peer=-1),
            _view(in_bay=True),
        ]
    )
    blocked = _view(peer=1)
    blocked[1, 1, 2] = 1  # The side bay is also occupied.
    views = _sensor(torch.cat([images, blocked[None]]))
    q, _ = Rule().tick(views, None)
    assert q.argmax(-1).tolist() == [4, 1, 0, 0, 0, 2, 2, 0]


def test_rotation_and_reflection_equivariance_on_individual_views():
    # Transform the sensor and the action offsets independently of the policy code.
    images = torch.stack([_view(in_bay=b, peer=p) for b in (False, True) for p in (None, -1, 1, 2)])
    rule = Rule()
    original, _ = rule.tick(_sensor(images), None)
    for mirror in (False, True):
        for k in range(4):
            views = images.flip(-1) if mirror else images
            transformed = torch.rot90(views, k, (-2, -1))
            q, _ = rule.tick(_sensor(transformed), None)
            expected = MOVES[original.argmax(-1)].copy()
            if mirror:
                expected[:, 1] *= -1
            for _ in range(k):
                expected = expected[:, ::-1].copy()
                expected[:, 0] *= -1
            assert (MOVES[q.argmax(-1)] == expected).all()


def test_single_agent_matches_any_team_slot_with_no_state_or_messages():
    rule = Rule()
    local = _sensor(_view(peer=2))
    reference, _ = rule.tick(local, None)
    assert reference.argmax(-1) == 1
    for slot in range(4):
        # Other slots, history, and the unused message cannot convey a signal.
        batch = torch.full((2, 4, 76), float("nan"))
        batch[1, slot, :75] = local[:75]
        q, memory = rule.tick(batch, torch.full((2, 4), slot), torch.full((2, 4, 32), float("nan")))
        assert torch.equal(q[1, slot], reference)
        assert not memory.any()
    assert not rule.state_dict()
    with pytest.raises(ValueError, match="local"):
        rule.tick(torch.zeros(1, 4, 101), None)


def test_all_original_pockets_solve_without_witness_or_blocked_command():
    cases = [c for c in conflicts.fixtures() if c.family == "pocket"]
    assert len(cases) == 8
    for case in cases:
        result = conflicts._rollout(replace(case, witness=()), actor=Rule())
        assert result["pair_success"] and result["team_success"]
        assert result["pair_detour"] and result["pocket_used"]
        assert result["arrival_ticks"] == [9, 5, 1, 1]
        assert result["blocked"] == 0
        assert result["pair_waits"] == 2
        assert tuple(result["positions"][1][0]) == case.pocket
        assert result["positions"][1][0] == result["positions"][2][0] == result["positions"][3][0]
        assert tuple(result["positions"][4][0]) == case.junction
