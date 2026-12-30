"""Memoryless local observability control for single-cell passing bays."""

import torch

# Standard POGEMA order, relative to the centre of the sensor.
WAIT = (0, 0)
MOVES = (WAIT, (-1, 0), (1, 0), (0, -1), (0, 1))
STEPS = MOVES[1:]


def _offset(a, b, n=1):
    return a[0] + n * b[0], a[1] + n * b[1]


def _cell(p):
    return 5 * (p[0] + 2) + p[1] + 2


def _choose(view):
    """Read exactly one flattened wall, occupancy and projected goal image."""
    wall, peer, goal = view[:25], view[25:50], view[50:]
    if goal.count(1) != 1:
        return WAIT
    r, c = divmod(goal.index(1), 5)
    r, c = r - 2, c - 2
    if abs(r) == abs(c):
        return WAIT  # No unique heading. Never break ties by compass direction.
    if abs(c) > abs(r):
        ahead = (0, 1 if c > 0 else -1)
    else:
        ahead = (1 if r > 0 else -1, 0)
    behind = (-ahead[0], -ahead[1])

    def clear(p):
        return not wall[_cell(p)] and not peer[_cell(p)]

    def traffic(origin):
        # Look along the aisle, up to the edge of this egocentric sensor.
        for n in (1, 2):
            p = _offset(origin, ahead, n)
            if wall[_cell(p)]:
                break
            if peer[_cell(p)]:
                return True
        return False

    exits = [p for p in STEPS if not wall[_cell(p)]]
    if len(exits) == 1:
        mouth = exits[0]
        # In a side bay, the only exit is perpendicular to the goal heading.
        if mouth not in (ahead, behind):
            return mouth if clear(mouth) and not traffic(mouth) else WAIT

    if ahead in exits and behind in exits and traffic(WAIT):
        # Leave a through aisle only for a unique open single-cell side bay.
        bays = [
            p
            for p in exits
            if p not in (ahead, behind)
            and clear(p)
            and sum(not wall[_cell(_offset(p, d))] for d in STEPS) == 1
        ]
        if len(bays) == 1:
            return bays[0]

    return ahead if clear(ahead) else WAIT


class Rule(torch.nn.Module):
    """CPU actor with no parameters, communication, clock or hidden state."""

    def tick(self, obs, prev, hidden=None):
        if obs.shape[-1] != 76:
            raise ValueError("expected 3 × 5 × 5 local features and a silent channel")
        views = obs[..., :75].reshape(-1, 75).tolist()
        actions = [MOVES.index(_choose(view)) for view in views]
        index = torch.tensor(actions, dtype=torch.long, device=obs.device).reshape(
            *obs.shape[:-1], 1
        )
        q = obs.new_zeros((*obs.shape[:-1], 5)).scatter_(-1, index, 1)
        return q, obs.new_zeros(index.shape)
