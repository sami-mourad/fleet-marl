"""Run portable checkpoint tests and the simulator-only validation study. No cluster required."""

import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "snapshot"))
import numpy as np
import pogema
import torch

from fleetbench.world import Task, channel, collect, layout, scores, validate


def scripted(t, eid=0, seed=7, split="train"):
    row, _ = collect(t, None, (eid, seed, 0), "scripted", 0.0, split, teacher=True)
    return row


class HandoffTests(unittest.TestCase):
    def test_snapshot(self):
        self.assertTrue(Path(pogema.__file__).is_relative_to(ROOT / "snapshot"))
        for name, sha in json.loads((ROOT / "snapshot/blobs.json").read_text()).items():
            raw = (ROOT / "snapshot" / name).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(), sha)

    def test_deterministic(self):
        a, b = scripted(Task()), scripted(Task())
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_reject_corrupt_joint_episode(self):
        t = Task()
        row = scripted(t)
        for key, idx, value in [
            ("order", 0, 2),
            ("reward", 0, 9.0),
            ("action", (0, 2), 7),
            ("valid", 0, False),
            ("obs", (0, 0, 0), np.nan),
        ]:
            bad = np.array([row])
            bad[key][0][idx] = value
            with self.assertRaises(ValueError):
                validate(t, bad, [(0, 7, 0)])
        with self.assertRaises(ValueError):
            validate(t, np.array([row]), [(0, 7, 1)])

    def test_truncated(self):
        t = Task(horizon=1)
        row = scripted(t)
        self.assertTrue(row["timeout"][0])
        self.assertFalse(row["terminal"][0])
        validate(t, np.array([row]), [(0, 7, 0)])

    def test_single_agent_success(self):
        t = Task(agents=1, stage=0)
        rows = np.array([scripted(t)])
        validate(t, rows, [(0, 7, 0)])
        self.assertEqual(scores(rows)["csr"], 1.0)
        self.assertLess(rows["valid"].sum(), t.horizon)

    def test_message(self):
        active = np.array([1, 1, 0, 1], bool)
        msg, bits = channel(np.array([1, 0, 1, 0], bool), active, "broadcast")
        np.testing.assert_allclose(msg, [0, 0.5, 0, 0.5])
        self.assertEqual(bits, 3)
        r = scripted(Task(comm="broadcast"))
        self.assertFalse(r["obs"][0, :, -1].any())
        for i in np.flatnonzero(r["valid"]):
            x, n = channel(r["blocked"][i], r["alive"][i + 1], "broadcast")
            np.testing.assert_allclose(r["obs"][i + 1, :, -1], x)
            self.assertEqual(r["bits"][i], n)

    def test_map_split(self):
        self.assertEqual(len({layout(Task(), k).tobytes() for k in ["train", "val", "test"]}), 3)


def pilot():
    cases = []
    # Diagnostic split only. Never open the test set for parameter choices.
    for stage in (0, 1, 2):
        t = Task(stage=stage)
        specs = [(i, 1000 + i, 0) for i in range(20)]
        rows = np.array([scripted(t, i, s, "val") for i, s, _ in specs])
        validate(t, rows, specs)
        cases.append(
            dict(
                stage=stage,
                episodes=len(rows),
                per_episode_bytes=t.dtype().itemsize,
                digest=hashlib.sha256(rows.tobytes()).hexdigest(),
                **scores(rows),
                episode_log=[
                    {
                        "seed": int(r["seed"]),
                        "ticks": int(r["valid"].sum()),
                        "arrived": int(r["arrived"].sum()),
                        "blocked": int(r["blocked"].sum()),
                    }
                    for r in rows
                ],
            )
        )
    return {
        "what": "development check only, no learning or runtime benchmark",
        "platform": platform.system(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pydantic": md.version("pydantic"),
        "gymnasium": md.version("gymnasium"),
        "pogema": pogema.__version__,
        "agents": 4,
        "horizon": 24,
        "split": "val",
        "policy": "privileged single-agent BFS",
        "cases": cases,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled")
    torch.set_num_threads(1)
    for folder in ["transport", "team"]:
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-v"],
            cwd=ROOT / "controls" / folder,
            check=True,
        )
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HandoffTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    report = pilot()
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open("x", encoding="utf8") as out:
            json.dump(report, out, indent=2)
    for case in report["cases"]:
        print({k: v for k, v in case.items() if k != "episode_log"})
