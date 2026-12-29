"""Exhaustively check the two count identities on tiny finite sets."""

import unittest
from collections import defaultdict
from itertools import product

import numpy as np
from extract import miss_bounds
from identification import alternative_bounds, delta_interval


class Bounds(unittest.TestCase):
    def test_area_information(self):
        for g in product(range(1, 4), repeat=3):
            for a in product(range(4), repeat=3):
                feasible = [range(max(0, u + v - 3), min(u, v) + 1) for u, v in zip(g, a)]
                by_total = defaultdict(list)
                for hits in product(*feasible):
                    by_total[sum(hits)].append(hits.count(0))
                for t, values in by_total.items():
                    endpoints = miss_bounds(np.array(g), np.array(a), t, pixels=3)
                    self.assertEqual(endpoints, (min(values), max(values)))

    def test_changed_reference(self):
        # Position state 0 absent, 1 in growth only, 2 in both masks.
        # Quotient by every feasible original/alternative label pattern.
        size = 5
        states = np.array(list(product(range(3), repeat=size)))
        base, increment = (states == 2).astype(int), (states == 1).astype(int)
        for g in range(1, size + 1):
            for b in range(1, size + 1):
                for u in range(max(0, g + b - size), min(g, b) + 1):
                    orig = (np.arange(size) < g).astype(int)
                    other = np.zeros(size, int)
                    other[:u] = other[g : g + b - u] = 1
                    t, f = base @ orig, base @ (1 - orig)
                    dt, df = increment @ orig, increment @ (1 - orig)
                    x, y = base @ other, increment @ other
                    values = defaultdict(list)
                    for i in range(len(t)):
                        sign = np.sign(y[i] * (b + t[i] + f[i]) - x[i] * (dt[i] + df[i]))
                        recovery = int(x[i] == 0 and y[i] > 0)
                        delta = (x[i] + y[i]) / (b + f[i] + t[i] + df[i] + dt[i] - x[i] - y[i])
                        delta -= x[i] / (b + f[i] + t[i] - x[i])
                        values[t[i], f[i], dt[i], df[i]].append((sign, recovery, delta * 100))
                    for stats, pairs in values.items():
                        args = [np.array([v]) for v in (g, b, u, *stats)]
                        res = alternative_bounds(*args, pixels=size)
                        s, h, d = zip(*pairs)
                        interval = delta_interval(
                            int(b + sum(stats[:2])),
                            int(sum(stats[2:])),
                            *[res[k] for k in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")],
                        )
                        self.assertAlmostEqual(interval[0], min(d))
                        self.assertAlmostEqual(interval[1], max(d))
                        self.assertEqual((res["sign_lo"], res["sign_hi"]), (min(s), max(s)))
                        self.assertEqual((res["recovery_lo"], res["recovery_hi"]), (min(h), max(h)))


if __name__ == "__main__":
    unittest.main()
