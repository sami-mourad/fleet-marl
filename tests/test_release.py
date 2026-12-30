"""Runbook and generated-report integrity checks. No hosted sessions required."""

import ast
import json
import os
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import nbformat
import pytest

from scripts.colab_setup import commands

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("notebook", "device"), [("CPU", "cpu"), ("GPU", "cuda"), ("TPU", "tpu")])
def test_notebook_and_isolated_worker(tmp_path, notebook, device):
    doc = nbformat.read(ROOT / "notebooks" / f"{notebook}.ipynb", as_version=4)
    nbformat.validate(doc)
    cells = [c for c in doc.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in cells)
    for cell in cells:
        ast.parse(cell.source)
    assert f'DEVICE = "{device}"' in cells[0].source
    plan = commands(tmp_path / "worker", device, ray=True)
    flat = " ".join(x for command in plan for x in command)
    assert ("torch_xla[tpu]==2.9.0" in flat) == (device == "tpu")
    assert ("cu126" in flat) == (device == "cuda")
    assert "torch==2.9.0" in flat and "requirements-ray.txt" in flat
    assert all(command[0] == str(tmp_path / "worker" / "bin" / "python") for command in plan[1:])


def test_cli_portable_without_importing_ray(tmp_path):
    path = tmp_path / "profile"
    cmd = [sys.executable, "-B", "-m", "fleetbench"]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run(
        [*cmd, "profile", str(path), "--batches", "1", "--repeats", "2"],
        cwd=ROOT,
        check=True,
        timeout=90,
        env=env,
    )
    result = subprocess.check_output(
        [*cmd, "verify", str(path)], cwd=ROOT, text=True, timeout=90, env=env
    )
    assert json.loads(result)["source_matches"]


def test_offline_report():
    class Report(HTMLParser):
        def __init__(self):
            super().__init__()
            self.sections = set()
            self.links = set()
            self.charts = 0
            self.tables = 0

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            assert tag not in ("script", "iframe")
            assert "src" not in attrs
            if tag == "section":
                self.sections.add("#" + attrs["id"])
            if tag == "a":
                self.links.add(attrs["href"])
            if tag == "svg":
                self.charts += 1
                assert attrs.get("aria-label")
            if tag == "table":
                self.tables += 1

    report = Report()
    report.feed((ROOT / "results" / "diagnostics.html").read_text(encoding="utf8"))
    report.close()
    assert report.links == report.sections and len(report.links) >= 4
    assert report.charts == 2 and report.tables >= 7
