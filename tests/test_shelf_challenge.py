"""Independent shortest-path certificates and POGEMA replay checks."""

import copy
import hashlib
import json
from collections import Counter
from functools import cache
from itertools import product

import numpy as np
import pytest
import torch

from fleetbench.learner import Actor
from fleetbench.world import layout
from scripts.shelf_challenge import TASK, assignment, evaluate, generate, verify


@pytest.fixture(scope="module")
def cases():
    return generate()


def test_selection_is_locked_before_evaluation(cases):
    assert len({r["seed"] for r in cases}) == 64
    assert Counter(c["family"] for c in cases) == {"delay": 32, "detour": 32}
    data = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
    assert (
        hashlib.sha256(data).hexdigest()
        == "33544413c9d3180b2db77c3b8485ac88a9cdd3444efd0413095ae3d0fd03cec1"
    )


def independent_distances():
    # All-pairs Floyd-Warshall, independent of the selector's cardinal BFS.
    xy = np.column_stack(np.divmod(np.arange(81), 9))
    adjacent = np.abs(xy[:, None] - xy[None, :]).sum(-1) == 1
    free = ~layout(TASK, "val").ravel().astype(bool)
    graph = adjacent & free[:, None] & free[None, :]
    dist = np.where(graph, 1, 999)
    np.fill_diagonal(dist, 0)
    for i in range(81):
        np.minimum(dist, dist[:, i, None] + dist[i, None, :], out=dist)
    return graph, dist


def can_finish(graph, dist, starts, goals, ids, wait):
    # Work down a DAG of strictly decreasing *summed* distances. Double waits
    # leave the pair state unchanged and cannot open a new option here.
    i, j = ids

    def moves(pos, goal):
        options = np.flatnonzero(graph[pos] & (dist[:, goal] == dist[pos, goal] - 1)).tolist()
        return options + ([pos] if wait else [])

    @cache
    def solve(a, b):
        if a == goals[i] or b == goals[j]:
            return True  # after retirement the survivor has an unobstructed shortest path
        for x, y in product(moves(a, goals[i]), moves(b, goals[j])):
            if x == y or x == b or y == a or (x, y) == (a, b):
                continue
            if solve(x, y):
                return True
        return False

    return solve(starts[i], starts[j])


def test_necessity_for_every_designated_pair(cases):
    graph, dist = independent_distances()
    for case in cases:
        starts, goals = assignment(case["seed"])
        assert len(set(starts + goals)) == 8
        assert dist[starts, goals].tolist() == case["individual_minima"]
        args = (graph, dist, starts, goals, case["pair"])
        assert not can_finish(*args, wait=False)
        assert can_finish(*args, wait=True) == (case["family"] == "delay")


def test_all_schedules_finish_within_cap_and_match_class(cases):
    report = verify(json.loads(json.dumps(cases)))
    assert report["summary"]["team_successes"] == 64
    assert report["summary"]["blocked"] == 0
    for r in report["cases"]:
        assert max(r["arrival_ticks"]) <= 24
        assert r["pair_extra_ticks"] > 0
        if r["family"] == "delay":
            assert r["pair_waits"] and not r["distance_increases"]
        else:
            assert r["pair_detour"] and r["distance_increases"] >= 1


def test_reject_corrupt_schedule_certificate_and_duplicate_seed(cases):
    with pytest.raises(ValueError, match="unique"):
        verify([cases[0], cases[0]])
    bad = copy.deepcopy(cases[:1])
    bad[0]["strict_states"] += 1
    with pytest.raises(ValueError, match="certificate"):
        verify(bad)
    bad = copy.deepcopy(cases[:1])
    bad[0]["witness"][0] = [0, 0, 0, 0]
    with pytest.raises(ValueError, match="replay"):
        verify(bad)


def test_no_witness_inputs_to_actor(cases):
    subset = cases[:2]
    stripped = [
        {k: v for k, v in c.items() if k not in ("witness", "arrival_ticks")} for c in subset
    ]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        actor = Actor(TASK).eval()
    assert evaluate(actor, subset) == evaluate(actor, stripped)
