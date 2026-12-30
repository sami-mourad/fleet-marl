"""Verify locked geometry, necessary movement and full simulator schedules without actors."""

from collections import Counter, deque
from itertools import product

from scripts import bay_cases, conflicts


def distance(x, y):
    return abs(x[0] - y[0]) + abs(x[1] - y[1])


def reachable(case, budget, close=False):
    """Two-agent relaxation with a total budget for distance-increasing steps."""
    free = case.free - {case.pocket} if close else case.free
    initial = (case.starts[:2], 0)
    queue = deque([initial])
    seen = {initial}
    while queue:
        pos, spent = queue.popleft()
        if pos == (None, None):
            return True
        choices = []
        for p in pos:
            options = [p]
            if p is not None:
                options.extend(n for n in free if n not in pos and distance(n, p) == 1)
            choices.append(options)
        for nxt in product(*choices):
            if nxt[0] == nxt[1]:
                continue
            cost = spent
            for p, n, g in zip(pos, nxt, case.goals[:2], strict=True):
                if p is not None and distance(n, g) > distance(p, g):
                    cost += 1
            if cost > budget:
                continue
            state = (
                tuple(None if n == g else n for n, g in zip(nxt, case.goals[:2], strict=True)),
                cost,
            )
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return False


def test_assignments_are_locked_and_disjoint_from_the_original_suite():
    cases = bay_cases.fixtures()
    assert (
        bay_cases.fingerprint()
        == "783f97b5adb51e42cc8626bd5002120fd7b977144f051e2939ae243b10332fe0"
    )
    assert len(cases) == 40
    assert Counter(c.family for c in cases) == {name: 8 for name in bay_cases.FAMILIES}
    original = conflicts.fixtures()
    assert not {c.free for c in cases}.intersection(c.free for c in original)
    assert len({c.id for c in cases + original}) == len(cases + original)
    # Renumbering or swapping two agents cannot make a new assignment.
    assert len({(c.free, frozenset(zip(c.starts, c.goals, strict=True))) for c in cases}) == len(
        cases
    )


def test_visibility_and_single_entrance():
    visible = 0
    for c in bay_cases.fixtures():
        assert len(c.free) == 10
        assert len(set(c.starts + c.goals)) == 8
        assert set(c.starts + c.goals) <= c.free
        assert {p for p in c.free if distance(p, c.pocket) == 1} == {c.junction}
        assert all(0 <= x <= 8 and 0 <= y <= 8 for x, y in c.free)
        gap = distance(*c.starts[:2])
        assert c.family.startswith(f"gap{gap}_")
        visible += int(gap <= conflicts.TASK.radius)
    assert visible == 16


def test_exhaustive_pair_search_proves_forced_detours():
    for c in bay_cases.fixtures():
        minimum = 2 if c.family.endswith("_back") else 1
        assert not reachable(c, minimum - 1)
        assert reachable(c, minimum)
        assert not reachable(c, 24, close=True)


def test_every_tape_solves_the_actual_four_agent_world():
    report = bay_cases.witnesses()
    assert report["summary"]["team_successes"] == 40
    assert report["summary"]["blocked"] == 0
    for c, r in zip(bay_cases.fixtures(), report["cases"], strict=True):
        assert r["id"] == c.id
        assert r["team_success"] and r["pocket_used"] and r["pair_detour"]
        assert max(r["arrival_ticks"]) == len(c.witness) <= conflicts.TASK.horizon
        assert r["actions"] == [list(step) for step in c.witness]
