"""Guard the paired navigation diagnostic against route and information leaks."""

import io
import json
from collections import Counter

import pytest
import torch

from scripts import diagnose_team as d


def test_actor_sees_only_local_input_and_mask_preserves_self():
    rows, _ = d.collect_batch(d.TASK, d.GoalSign(), d.SPECS[:2], 0, "val")
    obs = torch.tensor(rows["obs"][:, 0].copy())
    obs[..., 25:50] = 1
    hidden = d.mask_peers(obs)
    assert torch.all(hidden[..., 25:50].sum(-1) == 1)
    assert torch.all(hidden[..., 37] == 1)
    assert torch.all(obs[..., 25:50] == 1)
    torch.testing.assert_close(obs[..., :25], hidden[..., :25])
    torch.testing.assert_close(obs[..., 50:], hidden[..., 50:])

    class LocalOnly:
        def tick(self, local, previous, memory):
            assert local.shape == (2, 4, 76)
            assert torch.all(local[..., 25:50].sum(-1) == local[..., 37])
            return d.GoalSign().tick(local, previous, memory)

    masked, _ = d.collect_batch(d.TASK, d.HiddenPeers(LocalOnly()), d.SPECS[:2], 0, "val")
    assert rows.tobytes() == masked.tobytes()


def test_classify_active_decisions_and_wall_precedence():
    assert d.classify([0, 0], [0, 0], 1, set(), Counter()) == "wall"
    assert d.classify([1, 1], [1, 1], 4, set(), Counter({(1, 2): 2})) == "wall"
    assert d.classify([0, 0], [0, 0], 4, {(0, 1)}, Counter()) == "occupied"
    assert d.classify([0, 0], [0, 0], 4, set(), Counter({(0, 1): 2})) == "contested"
    assert d.classify([0, 0], [0, 0], 0, set(), Counter()) == "wait"
    with pytest.raises(ValueError, match="unexplained"):
        d.classify([0, 0], [0, 0], 4, set(), Counter())
    with pytest.raises(ValueError, match="post-retirement"):
        d.route(7, 0, [0, 1], [[0, 0], [0, 1], [0, 1]], [4, 0], ["move", "wait"])


def test_divergence_requires_physical_interference():
    team = d.route(7, 0, [0, 1], [[0, 0], [0, 0]], [4], ["occupied"])
    solo = d.route(7, 0, [0, 1], [[0, 0], [0, 1]], [4], ["move"])
    d.check_divergence(team, solo)
    with pytest.raises(ValueError, match="policy changed"):
        d.check_divergence({**team, "actions": [0]}, solo)
    with pytest.raises(ValueError, match="unexplained"):
        d.check_divergence({**team, "events": ["wall"]}, solo)
    with pytest.raises(ValueError, match="unpaired"):
        d.paired([team], [{**solo, "goal": [1, 0]}])


def test_isolated_bfs_has_optimal_routes_and_no_peer_blocks():
    output = io.StringIO()
    result = d.evaluate("bfs", None, output, specs=d.SPECS[:2])
    assert result["isolated"]["shortest_arrivals"] == 8
    assert set(result["isolated"]["outcomes"]) == {"move"}
    for line in output.getvalue().splitlines():
        pair = json.loads(line)
        assert pair["team"]["path"][0] == pair["isolated"]["path"][0]
        assert pair["team"]["goal"] == pair["isolated"]["goal"]
