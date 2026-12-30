"""Evidence guards and wall-attempt diagnostics."""

import pytest
import torch

from scripts import bay_eval, bay_report, bay_rule, bay_wait


def test_replay_identity_and_step_order():
    event = {
        "ids": list(range(16)),
        "step": 1,
        "scenario": 50,
        "loss": 0,
        "grad_norm": 0.1,
        "train_ticks": 384,
        "epsilon": 0.96,
        "abs_td": 0.01,
        "bits": 0,
    }
    plan = {"start": 0, "updates": 1, "heading": False}
    assert bay_report.verify_updates([event], [event], plan) == (384, 0)
    for fault in (
        {"step": 2},
        {"ids": [1] * 16},
        {"scenario": 51},
        {"loss": float("nan")},
        {"bits": 1},
    ):
        with pytest.raises(ValueError):
            bay_report.verify_updates([{**event, **fault}], [event], plan)
    with pytest.raises(ValueError):
        bay_report.verify_updates([event, event], [event], plan)


def test_contrast_preserves_seed_and_counts_regressions():
    def case(success):
        return {
            "family": "pocket",
            "stats": dict.fromkeys(
                ("early", "team", "early_team", "early_pass_team", "clean"), success
            ),
        }

    a = [case(1), case(0), case(0)]
    b = [case(0), case(1), case(1)]
    row = bay_report.contrast("shelves", "A-to-B", 16, a, b)[0]
    assert (row["gains"], row["losses"], row["delta"], row["seed"]) == (2, 1, 1, 16)


def test_wait_filter_keeps_occupied_nonwall_moves_and_the_executed_history():
    class Forward:
        def tick(self, obs, prev, h):
            assert prev.tolist() == [[0, 4]]
            q = torch.zeros(1, 2, 5)
            q[..., 4] = 1
            return q, h

    obs = torch.zeros(1, 2, 76)
    obs[0, 0, 13] = 1
    obs[0, 1, 25 + 13] = 1
    hidden = object()
    q, h = bay_wait.WaitAtWall(Forward()).tick(obs, torch.tensor([[0, 4]]), hidden)
    assert h is hidden and q.argmax(-1).tolist() == [[0, 4]]


def test_clean_rule_needs_no_wall_intervention():
    r = bay_eval.trials(bay_rule.Rule(), False, bay_wait.POCKET)
    for case, record in zip(bay_wait.POCKET, r, strict=True):
        assert record["stats"]["clean"] == 1
        assert bay_wait.relabel(case, record) == record["stats"]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("first_only", [1, 0, 0]), ("skip_first", [0, 0, 1]), ("lag_one", [0, 1, 0])],
)
def test_receiver_causal_and_resets(mode, expected):
    from scripts.bay_delay import Receiver

    class Echo:
        def tick(self, obs, prev, hidden):
            return obs[..., -1], 1

    receiver = Receiver(Echo(), mode)
    for _ in range(2):
        h = None
        got = []
        for flag in [1, 0, 1]:
            obs = torch.full((1, 4, 76), float(flag))
            value, h = receiver.tick(obs, None, h)
            assert obs[0, 0, -1] == flag
            got.append(int(value[0, 0]))
        assert got == expected
