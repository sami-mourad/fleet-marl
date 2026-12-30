"""Compare external time-limit bounds to explicit continuation schedules."""

import numpy as np

from scripts.return_window import bounds


def test_no_tail_after_retirement_and_first_possible_payment():
    r = np.array([[0.5, 0.5], [0.25, 0], [0, 0.25]])
    active = np.array([[False] * 4, [True] * 3 + [False], [False] + [True] * 3])
    lo, hi = bounds(r, active, 0.9)
    np.testing.assert_allclose(lo, [0.95, 0.25, 0.225])
    np.testing.assert_allclose(hi, [0.95, 0.25 + 0.75 * 0.9**2, 0.225 + 0.75 * 0.9**2])
    # A delayed payoff to two survivors lies strictly inside the bounds.
    assert lo[2] < 0.225 + 0.5 * 0.9**5 < hi[2]
