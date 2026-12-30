"""Exhaustive pair reachability plus four-agent POGEMA witness replays."""

import json
from collections import deque
from itertools import product

import pytest
import torch

from scripts.conflicts import evaluate, fixtures, replay, witnesses
from scripts.diagnose_team import GoalSign


def _distance(a, b):
    return sum(abs(u - v) for u, v in zip(a, b, strict=True))


def _pair_minimum(case, *, detours=True, close_pocket=False):
    """Remove both helpers and allow waits for any blocked movement.

    This relaxation includes every realizable pair trajectory. A cell occupied at
    the beginning of a tick stays unavailable until the next tick under block_both.
    BFS to exhaustion proves impossibility even without the horizon constraint.
    """
    free = case.free - {case.pocket} if close_pocket else case.free
    queue = deque([(case.starts[:2], 0)])
    seen = {case.starts[:2]}
    while queue:
        pair, time = queue.popleft()
        if pair == (None, None):
            return time
        available = free - set(pair)
        choices = []
        for i, pos in enumerate(pair):
            options = [pos]
            if pos is not None:
                goal = case.goals[i]
                for dest in available:
                    if _distance(pos, dest) != 1:
                        continue
                    if detours or _distance(dest, goal) <= _distance(pos, goal):
                        options.append(dest)
            choices.append(options)
        for a, b in product(*choices):
            if a == b and a is not None:
                continue
            nxt = tuple(None if p == g else p for p, g in zip((a, b), case.goals[:2], strict=True))
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, time + 1))
    return None


def test_exhaustive_necessity_and_witness_makespans():
    for case in fixtures():
        shortest = max(
            _distance(a, b) for a, b in zip(case.starts[:2], case.goals[:2], strict=True)
        )
        optimum = _pair_minimum(case)
        assert optimum == len(case.witness) > shortest
        if case.family == "pocket":
            assert optimum == 9
            assert _pair_minimum(case, detours=False) is None
            assert _pair_minimum(case, close_pocket=True) is None
        else:
            assert _pair_minimum(case, detours=False) == 5


def test_four_distinct_start_goal_pairs_and_asymmetric_variants():
    cases = fixtures()
    assert len({c.id for c in cases}) == 16
    signatures = set()
    for c in cases:
        assert len(set(c.starts + c.goals)) == 8
        assert set(c.starts + c.goals) <= c.free
        # Treat all agents as interchangeable when checking for duplicate layouts.
        signatures.add((c.free, frozenset(zip(c.starts, c.goals, strict=True))))
    assert len(signatures) == 16


def test_tapes_replay_inside_real_simulator_in_all_orientations():
    report = json.loads(json.dumps(witnesses(), allow_nan=False))
    assert report["summary"]["team_successes"] == 16
    assert report["summary"]["blocked"] == 0
    for case, r in zip(fixtures(), report["cases"], strict=True):
        assert replay(case, r["actions"]) == r
        assert r["team_success"] and r["pair_success"]
        assert r["pair_waits"] == 2
        if case.family == "crossing":
            assert not r["pair_detour"]
            assert r["pair_extra_ticks"] == 2
            assert r["pair_junction_ticks"] == [1, 3]
        else:
            assert r["pair_detour"] and r["pocket_used"]
            assert r["pair_extra_ticks"] == 4


def test_independent_shortest_moves_never_resolve_the_conflict():
    result = evaluate(GoalSign())
    assert result["summary"]["individual_arrivals"] == 32
    assert result["summary"]["pair_arrivals"] == 0
    for case, r in zip(fixtures(), result["cases"], strict=True):
        assert r["arrival_ticks"] == [None, None, 1, 1]
        assert r["pair_blocked"] == 48
        assert r["pair_waits"] == 0
        assert replay(case, r["actions"]) == r


def test_actor_receives_only_local_features_and_reset_history():
    class Observe:
        def __init__(self):
            self.resets = 0

        def tick(self, obs, prev, hidden):
            assert obs.shape == (1, 4, 76)
            assert not obs[..., 75].any()
            if hidden is None:
                self.resets += 1
                assert (prev == 5).all()
            else:
                assert (prev == 0).all()
            return torch.zeros(1, 4, 5), torch.ones(1, 4, 32)

    actor = Observe()
    report = evaluate(actor)
    assert actor.resets == 16
    assert report["summary"]["waits"] == 16 * 4 * 24
    assert report["summary"]["pair_successes"] == 0
    assert report["summary"]["mean_capped_cost"] == 96


def test_replay_rejects_truncated_tape_or_retired_agent_action():
    case = fixtures()[0]
    with pytest.raises(ValueError, match="incomplete"):
        replay(case, case.witness[:-1])
    invalid = [list(step) for step in case.witness]
    invalid[1][2] = 3
    with pytest.raises(ValueError, match="invalid"):
        replay(case, invalid)
