"""Finite checks of strict ties, connectivity, small samples and Fig. 1."""

import unittest
from itertools import product

import numpy as np
from policy import level, opened, threshold, witness


class Rules(unittest.TestCase):
    def test_finite_rank(self):
        self.assertTrue(np.isinf(threshold(range(18))))
        self.assertEqual([threshold(range(1, n + 1)) for n in (19, 39, 59)], [19, 38, 57])
        self.assertEqual(threshold([4] * 19), 4)

    def test_event(self):
        self.assertEqual(level(np.eye(3), 3), 1)
        for v in product(range(3), repeat=4):
            s = np.array(v).reshape((2, 2))
            for a in range(1, 5):
                z = level(s, a)
                self.assertLessEqual(z, s.max())
                last = np.ones(s.shape, bool)
                for t in (-1, 0, 1, 2):
                    emitted = opened(s > t, a)
                    self.assertEqual(emitted.any(), z > t)
                    self.assertTrue((emitted <= last).all())
                    last = emitted

    def test_example(self):
        truth, (a, b) = witness()
        self.assertTrue((a <= b).all())
        self.assertEqual([(mask & truth).any((1, 2)).sum() for mask in [a, b]], [1, 2])


if __name__ == "__main__":
    unittest.main()
