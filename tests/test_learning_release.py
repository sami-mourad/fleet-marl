"""Release packaging must preserve the frozen QMIX contract and original fit receipts."""

from zipfile import ZipFile, ZipInfo

import pytest

from fleetbench import records
from scripts import freeze_mask, mixing_train
from tools import sanitize_learning


def test_archive_pin_is_the_only_change_to_the_original_contract():
    historical = records.read(mixing_train.LOCK)
    assert mixing_train.hashes()["masked-baseline.json"] == (
        "763fc6f9b79c4fc48f2b936aefdd258b1a28e5524fede37bb6aaf11c43c8d3a4"
    )
    assert sanitize_learning.ORIGINALS[historical["archive"]["sha256"]] == "wall"
    assert freeze_mask.SHA256 != historical["archive"]["sha256"]
    historical["archive"]["sha256"] = freeze_mask.SHA256
    assert historical == records.read(freeze_mask.LOCK)


def test_normalization_preserves_arbitrary_bytes_and_rejects_unknown_inputs(tmp_path, monkeypatch):
    original = tmp_path / "original.zip"
    output = tmp_path / "normalized.zip"
    payloads = {"fit/run.json": b'{"seed":16}\n', "fit/actor.pt": bytes(range(256))}
    with ZipFile(original, "w") as archive:
        archive.comment = b"discard this"
        for name, data in payloads.items():
            info = ZipInfo(name, (2025, 3, 2, 1, 0, 0))
            info.comment = b"discard this too"
            archive.writestr(info, data)

    with pytest.raises(ValueError, match="original RC2"):
        sanitize_learning.repack(original, output)
    assert not output.exists()

    monkeypatch.setitem(sanitize_learning.ORIGINALS, records.sha(original), "wall")
    sanitize_learning.repack(original, output)
    with ZipFile(output) as archive:
        assert archive.namelist() == sorted(payloads)
        assert archive.comment == b""
        for info in archive.infolist():
            assert archive.read(info) == payloads[info.filename]
            assert info.external_attr == 0o100644 << 16
            assert info.date_time == (2000, 1, 1, 0, 0, 0)
            assert info.comment == info.extra == b""

    with pytest.raises(FileExistsError):
        sanitize_learning.repack(original, output)
    other = tmp_path / "repeat.zip"
    sanitize_learning.repack(original, other)
    assert output.read_bytes() == other.read_bytes()
