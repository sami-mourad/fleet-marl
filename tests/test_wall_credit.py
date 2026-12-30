"""Check request reconstruction and the split between proposal credit and GRU history."""

import numpy as np
import pytest
import torch

from scripts import bay_policy as bp
from scripts import bay_practice as practice
from scripts import wall_credit as credit
from scripts import wall_policy as wp


class Fixed:
    """A history-independent actor lets raw dispatch reveal the actual proposal tape."""

    def __init__(self, commands=(2, 2, 4, 4)):
        self.q = torch.eye(5)[list(commands)]

    def tick(self, obs, prev, hidden):
        return self.q.expand(len(obs), -1, -1), torch.zeros_like(prev)


@pytest.mark.parametrize("eps", (0.0, 0.37, 1.0))
def test_reconstructed_requests_equal_independent_raw_dispatch_including_retirement(eps):
    # A wall hit and a wait keep the same cells occupied under block_both.
    # Fixed ignores previous actions, so both simulations must trace the same path.
    specs = [(17, 23, 0), (33, 42, 4), (919, 42, 28), (28, 1001, 8)]
    cases = [practice.room(0), practice.room(0), None, practice.room(8)]
    rows, greedy = wp.collect(Fixed(), specs, eps, "wait", cases=cases)
    raw = bp.collect(Fixed(), specs, eps, False, cases=cases)
    original = rows.tobytes(), greedy.tobytes()
    proposals = credit.requests(rows, greedy, eps)
    assert (rows.tobytes(), greedy.tobytes()) == original
    np.testing.assert_array_equal(proposals, raw["action"])
    for field in ("alive", "valid", "state", "reward", "arrived", "terminal", "timeout"):
        np.testing.assert_array_equal(rows[field], raw[field])
    live = rows["alive"][:, :-1]
    assert (rows["valid"][..., None] & ~live).any()
    assert not proposals[~live].any()
    assert (proposals != rows["action"]).any()
    if eps:
        assert (proposals != greedy).any()
        assert ((proposals != greedy) & (proposals != rows["action"])).any()
    order = [2, 3, 1, 0]
    np.testing.assert_array_equal(
        credit.requests(rows[order], greedy[order], eps), proposals[order]
    )


def test_dispatch_rejects_legal_substitution_and_preserves_blocked_peer_commands():
    specs = [(8, 23, 4)]
    rows, greedy = wp.collect(Fixed(), specs, 0, "wait", cases=[practice.room(0)])
    assert greedy[0, 0, 0] == 2 and rows["action"][0, 0, 0] == 0
    greedy[0, 0, 0] = 1  # Entering the bay would move A.
    with pytest.raises(ValueError, match="dispatch disagree"):
        credit.requests(rows, greedy, 0)

    rows, greedy = wp.collect(Fixed((4, 3, 4, 4)), specs, 0, "wait", cases=[practice.room(0)])
    assert rows["blocked"][0, 0, :2].all()
    assert rows["action"][0, 0, :2].tolist() == [4, 3]
    credit.verify_dispatch(rows, greedy)
    greedy[0, 0, 0] = 0
    with pytest.raises(ValueError, match="dispatch disagree"):
        credit.verify_dispatch(rows, greedy)


def test_both_replay_histories_use_dispatch_but_double_q_credits_actual_proposals():
    rows, greedy = wp.collect(Fixed(), [(17, 23, 0)], 0.37, "wait", cases=[practice.room(0)])
    proposals = credit.requests(rows, greedy, 0.37)
    model = bp.learner("plain", 16)
    practice.extend_mixer(model)
    obs = torch.from_numpy(rows["obs"].copy())
    executed = torch.from_numpy(rows["action"].copy()).long()
    requested = torch.from_numpy(proposals).long()
    assert (requested != executed).any()
    assert (requested != torch.from_numpy(greedy)).any()

    # Different winners expose accidental target-network selection. Preserve recurrent
    # sensitivity so feeding a rejected request into the next step changes the output.
    expected, outputs, utilities = [], [], []

    def record_actor(module, args, output):
        outputs.append(output.detach().clone())

    def record_mixer(module, args):
        utilities.append(args[1].detach().clone())

    with torch.no_grad():
        for net, winner in ((model.online, 2), (model.target, 4)):
            actor = net["actor"]
            actor.head.bias[winner] += 10
            oracle = actor(obs, executed)
            assert (oracle.argmax(-1) == winner).all()
            assert not torch.equal(oracle, actor(obs, requested))
            expected.append(oracle)
            actor.register_forward_pre_hook(credit.executed_history)
            actor.register_forward_hook(record_actor)
            net["mixer"].register_forward_pre_hook(record_mixer)

    data = practice.mixed_batch(rows, False)
    data["action"] = proposals
    saved = data.tobytes()
    model.update(data)
    assert data.tobytes() == saved
    assert len(outputs) == len(utilities) == 2
    for actual, oracle in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, oracle, atol=0, rtol=0)

    current, delayed = expected
    chosen = current[:, :-1].gather(-1, requested[..., None]).squeeze(-1)
    torch.testing.assert_close(utilities[0], chosen)
    assert not torch.equal(chosen, current[:, :-1].gather(-1, executed[..., None]).squeeze(-1))
    alive = torch.from_numpy(rows["alive"][:, 1:].copy())
    next_requests = current[:, 1:].argmax(-1).masked_fill(~alive, 0)
    assert (alive & obs[:, 1:, :, 17].bool()).any()  # Down can still win at a wall.
    future = delayed[:, 1:].gather(-1, next_requests[..., None]).squeeze(-1)
    torch.testing.assert_close(utilities[1], future)
