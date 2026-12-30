"""The serial comparator must use the same deliberately delayed snapshot."""

import copy
import itertools
import json

import pytest
import torch

from fleetbench.collector import actor_hash, collect_batch
from fleetbench.learner import Learner
from fleetbench.world import Task
from scripts import pipeline


def test_stage_overlap_is_interval_intersection():
    assert pipeline.overlap_ns(3, 9, 4, 14) == 5
    assert pipeline.overlap_ns(3, 9, 9, 14) == 0
    assert pipeline.overlap_ns(3, 9, 1, 10) == 6
    assert pipeline.overlap_ns(3, 9, 0, 1) == 0


def test_snapshot_is_an_independent_policy():
    task = Task(horizon=2)
    learner = Learner(task, 7)
    actor, receipt = pipeline.snapshot(learner)
    rows, _ = collect_batch(task, actor, [(i, i + 7, 0) for i in range(2)], 0.5)
    learner.update(rows)
    assert actor_hash(actor) == receipt["policy"] != actor_hash(learner.actor)
    assert not actor.training and all(not p.requires_grad for p in actor.parameters())


def test_local_pipeline_replays_same_policy_and_data(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report = pipeline.run(tmp_path, Task(horizon=3), [7], 4, "cpu", True)
    finally:
        torch.set_num_threads(previous)
    events = list(map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()))
    for trial in report["trials"]:
        mode = trial["mode"]
        rows = [e for e in events if e["mode"] == mode]
        assert [r["version"] for r in rows] == [0, 0, 1, 2]
        assert [r["policy_lag"] for r in rows] == [0, 1, 1, 1]
        assert rows[0]["policy"] == rows[1]["policy"] != rows[2]["policy"]
        assert [i for r in rows for i in r["ids"]] == list(range(32))
        assert all(r["collect_end_ns"] <= r["update_start_ns"] for r in rows)
        for left, right in itertools.pairwise(rows):
            assert right["snapshot_ns"] <= left["update_start_ns"]
            assert right["overlap_ns"] == pipeline.overlap_ns(
                right["collect_start_ns"],
                right["collect_end_ns"],
                left["update_start_ns"],
                left["update_end_ns"],
            )
            if mode != "vector_async":
                assert right["collect_start_ns"] >= left["update_end_ns"]
        assert trial["delivery_age_ms"]["n"] == (32 if mode == "scalar" else 8)
        assert trial["work"]["updates"] == 4
    assert len({r["work"]["trace"] for r in report["trials"]}) == 1
    broken = copy.deepcopy(report["trials"])
    broken[0]["work"]["trace"] = "corrupt"
    with pytest.raises(ValueError, match="unequal"):
        pipeline.paired(broken, [7], report["modes"])
    with pytest.raises(ValueError, match="incomplete"):
        pipeline.paired(broken[:-1], [7], report["modes"])
