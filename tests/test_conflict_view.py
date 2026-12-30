"""The viewer joins by case identity and checks actual movement in POGEMA."""

import pytest

from scripts import conflict_view as view
from scripts import conflicts


def test_join_uses_identity_and_rejects_duplicate_or_modified_cases():
    crossing, pocket = conflicts.fixtures()[::8]
    cases = {case.id: case for case in (crossing, pocket)}
    rows = [conflicts.replay(case, case.witness) for case in (pocket, crossing)]
    traces = view.traces(cases, {"cases": rows})
    for case in cases.values():
        trace = traces[case.id]
        assert trace["path"][0] == list(map(view.cell, case.starts))
        assert len(trace["path"]) == len(case.witness) + 1
        assert trace["moves"] == list(map(list, case.witness))
        assert trace["blocked"] == 0 and trace["waits"] == 2
    with pytest.raises(ValueError, match="case ID"):
        view.traces(cases, {"cases": rows + rows[:1]})
    rows[0]["positions"][1][0] = [0, 0]
    with pytest.raises(ValueError, match="replay mismatch"):
        view.traces(cases, {"cases": rows})
