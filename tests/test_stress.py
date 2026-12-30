"""Intervention isolation and behavior-history tests."""

import numpy as np
import torch

from fleetbench.learner import Learner
from scripts import stress


def test_static_filter_never_masks_wait_or_occupancy():
    obs = torch.zeros(1, 76)
    obs[0, [12, 7, 17, 11, 25 + 13, 63, 75]] = 1
    q = torch.tensor([[0.0, 9.0, 8.0, 7.0, 1.0]])
    result = stress.avoid_walls(q, obs)
    assert result.argmax(-1).item() == 4
    assert result[0, 0] == 0 and result[0, 4] == 1
    obs[0, 13] = 1
    assert stress.avoid_walls(q, obs).argmax(-1).item() == 0


def test_noise_is_scenario_keyed_and_actor_observes_executed_wait():
    specs = stress.SPECS[:2]
    assert np.array_equal(stress.tape(specs)[::-1], stress.tape(specs[::-1]))

    class Probe:
        def tick(self, obs, prev, hidden):
            assert (prev == (5 if hidden is None else 0)).all()
            return torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]).expand(*prev.shape, 5), torch.zeros_like(
                prev
            )

    rows, requested = stress.execute(Probe(), False, np.ones((2, 24, 4), bool), specs)
    assert (requested == 1).all()
    assert (rows["action"] == 0).all()


def test_chunk_carry_preserves_utilities_reset_changes_them():
    specs = stress.SPECS[:2]
    actor = Learner(stress.TASK, 7).actor.eval()
    rows, _ = stress.execute(actor, False, np.zeros((2, 24, 4), bool), specs)
    result = stress.chunk_audit(actor, rows)
    assert result["carry"]["max_abs_utility_delta"] == 0
    assert result["carry"]["disagreements"] == 0
    assert result["reset"]["max_abs_utility_delta"] > 0
    assert all(x["sum_abs_utility_delta"] == 0 for x in result["reset"]["ticks"][:6])
