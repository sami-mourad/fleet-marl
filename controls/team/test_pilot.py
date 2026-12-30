import unittest

import torch

from pilot import Mixer, corpus, fetch, run


class ReplayTests(unittest.TestCase):
    def test_stale_slot(self):
        records, team = corpus(0)
        parts = [a.clone() for a in records.unbind(1)]
        parts[1][0] = parts[1][2]
        with self.assertRaises(ValueError):
            fetch(parts, team, torch.tensor([0]))

    def test_wrong_owner(self):
        records, team = corpus(0)
        with self.assertRaises(ValueError):
            fetch(list(reversed(records.unbind(1))), team, torch.tensor([5]))

    def test_terminal(self):
        _, team = corpus(4)
        self.assertEqual(team[:7, 3].tolist(), [0, 0, 0, 0, 0, 1, 0])

    def test_monotonicity(self):
        model = Mixer()
        values = torch.randn(5, 3, requires_grad=True)
        model(torch.ones(5, 1), values).sum().backward()
        self.assertTrue(torch.all(values.grad >= 0))

    def test_pair(self):
        torch.set_num_threads(1)
        a, b = run(5, False, 15), run(5, True, 15)
        for key in ["consumed_sha256", "weights_sha256"]:
            self.assertEqual(a[key], b[key])
