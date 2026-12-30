import tempfile
import unittest
from pathlib import Path

from replay import checkpoint, experiment, ledger, restore, run


class TestReplay(unittest.TestCase):
    def test_pair(self):
        self.assertTrue(experiment()["resume_equal"])

    def test_reject_changed_plan_and_damage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "state.json"
            work = ledger()
            checkpoint(p, run(work, "direct", stop=7)[0])
            with self.assertRaises(ValueError):
                restore(p, ledger(seed=49)[2])
            p.write_text(p.read_text().replace('"next_batch": 7', '"next_batch": 8'))
            with self.assertRaises(ValueError):
                restore(p, work[2])

    def test_edge_restarts(self):
        work = ledger()
        for n in (0, 1, 119, 120):
            start, _ = run(work, "direct", stop=n)
            self.assertEqual(run(work, "wire", start=start)[0], run(work, "direct")[0])
