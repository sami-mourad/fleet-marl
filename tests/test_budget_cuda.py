"""Check fresh-worker CUDA startup ordering without requiring a GPU."""

import pytest

from scripts import budget


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
def test_budget_memory_counters(monkeypatch, device_name):
    device = budget.torch.device(device_name)
    events = []

    class ReachedModel(Exception):
        pass

    def stop_at_model(*args):
        events.append("model")
        raise ReachedModel

    monkeypatch.setattr(budget.qmix_probe, "train_batch", lambda *args: [])
    monkeypatch.setattr(budget.qmix_probe, "make_learner", stop_at_model)
    monkeypatch.setattr(budget.torch.cuda, "init", lambda: events.append("init"))
    monkeypatch.setattr(
        budget.torch.cuda, "reset_peak_memory_stats", lambda dev: events.append(("reset", dev))
    )
    with pytest.raises(ReachedModel):
        budget.probe(None, [], ("recipe", 32, 256, 0.001), 10, device, 20)
    expected = [] if device.type == "cpu" else ["init", ("reset", device)]
    assert events == expected + ["model"]
