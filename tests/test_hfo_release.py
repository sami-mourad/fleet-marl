"""The public HFO representation must keep causal data and license provenance intact."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import sanitize_hfo as package

ROOT = Path(__file__).resolve().parents[1]


def test_hfo_notices_cover_the_exact_patch():
    base = ROOT / "controls/hfo"
    targets = re.findall(r"^--- a/(.+)$", (base / "pinned.patch").read_text(), re.MULTILINE)
    notice = (base / "NOTICE.md").read_text()
    assert len(targets) == 11
    assert sorted(targets) == sorted(re.findall(r"^\| `([^`]+)` \|", notice, re.MULTILINE))
    assert (ROOT / "LICENSE").read_text().startswith("MIT License\n")
    for name, pin in {
        "HFO-LICENSE": "9713f472eccf4f9328b54999115f5c6a72512644e2890dc75d402e278bc4ae1f",
        "licenses/LGPL-3.0.txt": "a853c2ffec17057872340eee242ae4d96cbf2b520ae27d903e1b2fef1a5f9d1c",
        "licenses/GPL-3.0.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    }.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == pin
        assert "controls/hfo/" + name in package.NOTICES
        assert f"({name})" in notice


def test_redactions_preserve_session_alignment_and_reject_unreviewed_input(tmp_path, monkeypatch):
    original = tmp_path / "capture.zip"
    output = tmp_path / "out.zip"
    files = {}
    command = b'{"kind":"step", "cycle":7,"monotonic_ns":123456789}\n'
    for group, port in [("first", 31000), ("repeat", 31100)]:
        root = f"hfo-evidence/{group}/"
        plan = {"port": port, "matrix": ["trial"]}
        files[root + "plan.json"] = package.pretty(plan)
        start = {"kind": "start", "args": ["--port", str(port)], "port": port, "pid": 72, "n": 1}
        files[root + "trial/events.jsonl"] = (
            json.dumps(start).encode() + b'\n{"kind":"connect","pid":73}\n' + command
        )
        files[root + "trial/server.out"] = f"\t2024-05-06 11:22:33\nserver_port={port},\n".encode()
        files[root + "manifest.json"] = package.pretty(package.manifest(files, root))
    with ZipFile(original, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    with pytest.raises(ValueError, match="original RC2"):
        package.repack(original, output)
    assert not output.exists()
    monkeypatch.setattr(package, "ORIGINAL", hashlib.sha256(original.read_bytes()).hexdigest())
    package.repack(original, output)
    with ZipFile(output) as z:
        for name in package.NOTICES:
            assert z.read("hfo-evidence/notices/" + name) == (ROOT / name).read_bytes()
        result = {name: z.read(name) for name in files}
    for group, port in [("first", 20000), ("repeat", 20100)]:
        root = f"hfo-evidence/{group}/"
        assert json.loads(result[root + "plan.json"])["port"] == port
        lines = result[root + "trial/events.jsonl"].splitlines(keepends=True)
        start, connect = map(json.loads, lines[:2])
        assert start["port"] == port and start["args"] == ["--port", str(port)]
        assert (start["pid"], connect["pid"]) == (9000001, 9000002)
        assert lines[2] == command
        assert (
            result[root + "trial/server.out"]
            == f"\t[wall clock removed]\nserver_port={port},\n".encode()
        )
        assert package.manifest(result, root) == json.loads(result[root + "manifest.json"])
    with pytest.raises(FileExistsError):
        package.repack(original, output)
