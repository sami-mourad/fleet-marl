"""Source-only baseline checks and failure paths that do not need a model download."""

import csv
from copy import deepcopy

import pytest

from fleetbench import records
from scripts import freeze_mask as freeze


def test_locked_reference_covers_standard_mask_in_every_seed():
    reference = records.read(freeze.LOCK)
    assert reference["archive"] == {"name": freeze.ARCHIVE, "sha256": freeze.SHA256}
    assert reference["contract"] == freeze.contract()
    assert reference["step"] == reference["contract"]["training"]["updates"] == 2912
    assert reference["contract"]["evaluation"]["wall_features_by_action"] == [None, 7, 17, 11, 13]
    assert reference["contract"]["training"]["rule"] == "mask"
    assert reference["contract"]["evaluation"]["rule"] == "mask"
    actors = reference["actors"]
    assert [a["seed"] for a in actors] == list(range(16, 22))
    assert len({a["tensor_sha256"] for a in actors}) == 6
    for a in actors:
        assert a["weights"] == f"wall-evidence/fits/mask-{a['seed']}/actor-2912.pt"
    assert {
        (a["seed"], g): counts for a in actors for g, counts in a["results"].items()
    } == freeze.published()
    for g, counts in reference["totals"].items():
        for metric, total in counts.items():
            assert total == sum(a["results"][g][metric] for a in actors)
    assert reference["totals"]["fresh"]["yield_clean"] == 61
    assert reference["totals"]["fresh"]["unaided"] == 0
    assert reference["totals"]["validation"]["team"] == 560


def test_changed_archive_is_rejected_before_unpacking(tmp_path):
    bogus = tmp_path / freeze.ARCHIVE
    bogus.write_bytes(b"invalid archive")
    with pytest.raises(ValueError, match="digest"):
        freeze.verify(bogus)


@pytest.mark.parametrize("change", ["duplicate", "substitute"])
def test_masked_cohort_rejects_duplicates_and_mixed_exploration(tmp_path, monkeypatch, change):
    with freeze.TABLE.open() as f:
        rows = list(csv.DictReader(f))
    index = next(i for i, r in enumerate(rows) if r["train"] == r["execute"] == "mask")
    if change == "duplicate":
        rows.append(rows[index])
    else:
        rows[index]["train"] = "bridge"
    broken = tmp_path / "wall.csv"
    with broken.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(freeze, "TABLE", broken)
    with pytest.raises(ValueError, match="masked result"):
        freeze.published()


@pytest.mark.parametrize("change", ["weight", "mask", "seed"])
def test_cannot_silently_change_a_frozen_actor(monkeypatch, change):
    altered = deepcopy(records.read(freeze.LOCK))
    if change == "weight":
        altered["actors"][0]["weights_sha256"] = altered["actors"][1]["weights_sha256"]
    elif change == "mask":
        altered["contract"]["evaluation"]["mask_peers"] = True
    else:
        altered["actors"].pop()
    monkeypatch.setattr(freeze, "freeze", lambda _: altered)
    with pytest.raises(ValueError, match="frozen release"):
        freeze.verify(None)
