"""Finite enumeration of all mixtures, ties and alternative references."""

import unittest
from itertools import product

import numpy as np
from exchange import extrema, histogram, paired_changes
from extract import localization_quality
from identification import invariant_alternative


class Exchange(unittest.TestCase):
    def test_degenerate_groups(self):
        zero = np.zeros(2, dtype=int)
        missed = zero > 0
        with self.assertRaises(ValueError):
            paired_changes(zero, zero, zero, zero, zero, missed, missed)
        with self.assertRaises(ValueError):
            paired_changes(zero, zero, zero, zero, zero + 1, missed, missed, ~missed)

    def test_all_mixtures(self):
        # All pairs of true/false change patterns in a two-image, two-pixel
        # case plus a normal, including empty marks and exact ties.
        for values in product(range(2), repeat=10):
            a, b, c, d, e, f, g, h, i, j = values
            t, p = np.array([a, b, 0]), np.array([c, d, e])
            u, q = np.array([f, g, 0]), np.array([h, i, j])
            y = np.array([True, True, False])
            for balanced in (False, True):
                rows, idx = histogram(t, p, u, q, t > 0, u > 0, y if balanced else None)
                directions = [(r["dt"], r["df"]) for r in rows]
                mass = [r["mass"] for r in rows]
                w = np.array([1, 1, 2 if balanced else 1])
                T, Q = t.sum(), 2 + w @ p
                bounds = extrema(T, Q, directions, mass, idx)
                for k in range(3):
                    signs = []
                    for bits in product((0, 1), repeat=2):
                        choice = np.array(list(bits[:k]) + [0] + list(bits[k:]))
                        s = np.where(choice, u, t).sum()
                        den = 2 + w @ np.where(choice, q, p)
                        choice[k] = 1
                        new = np.where(choice, u, t).sum()
                        newer_den = 2 + w @ np.where(choice, q, p)
                        signs.append(np.sign(new * den - s * newer_den))
                    self.assertEqual(tuple(np.sign(bounds[k])), (min(signs), max(signs)))

    def test_half_boundary(self):
        # A strict or tied preference for a full miss forces image IoU < 1/2.
        # Other images supply intersection u and union q. The focal weight is w.
        for g in range(1, 6):
            for t, fh, fm, u, q, w in product(
                range(1, g + 1), range(7), range(5), range(8), range(8), (1, 3)
            ):
                if u > q:
                    continue
                den = q + w * (g + fm)
                if u * (q + w * (g + fh)) >= (u + w * t) * den:
                    self.assertLess(2 * t, g + fh)
                    self.assertLessEqual(t * (den + u), u * (g + fh))
        # Witness approaching one half from below.
        for g in (1, 4, 50, 1000):
            k, fh = g * g + 1, g + 1
            self.assertGreater(k * (k + g + fh), (k + g) ** 2)

    def test_complete_pair_and_single_changes(self):
        # Improving the second image more than offsets losing a half-IoU
        # localization on the first. Last column is a normal image.
        t = np.array([[2, 0, 0], [0, 9, 0]])
        f = np.array([[2, 0, 0], [0, 0, 0]])
        g = np.array([2, 9, 0])
        y, hit = g > 0, t > 0
        h, gain, loss = paired_changes(t[0], f[0], t[1], f[1], g, hit[0], hit[1], y)
        self.assertFalse(gain.any() or loss.any())
        row, _ = localization_quality(t, f, hit, g, y, 0, 1, gain, loss)
        self.assertEqual((row["cal_sign"], row["loss5"], row["gain9"]), (1, 1, 1))
        self.assertAlmostEqual(row["loss_cost"], 100 * (11 / 13 - 9 / 11))
        tie, _ = localization_quality(t, f, hit, g, y, 0, 0, gain, loss)
        self.assertEqual(tie["cal_sign"], 0)

    def test_alternative_placement(self):
        # Two images. Summarize all nested sets on small lattices
        # by their counts on the original reference. Consider all choices
        # on the other image and all placements under the second reference.
        saw_positive = False
        for orig, alt in [
            ([1, 1, 0], [0, 1, 1]),
            ([1, 1, 0], [1, 0, 0]),
            ([1, 1, 0], [1, 1, 0]),
            ([1, 0, 0, 0], [1, 0, 0, 0]),
            ([1, 1, 0, 0], [1, 0, 0, 0]),
        ]:
            states = np.array(list(product(range(3), repeat=len(orig))))
            old = np.array(orig)
            new = np.array(alt)
            base, inc = (states == 2).astype(int), (states == 1).astype(int)
            p, r = base @ old, base @ (1 - old)
            dp, dr = inc @ old, inc @ (1 - old)
            bins = {}
            for k, pattern in enumerate(zip(p, r, dp, dr)):
                bins.setdefault(pattern, []).append((int(base[k] @ new), int(inc[k] @ new)))
            g = np.array([old.sum()] * 2)
            g2 = np.array([new.sum()] * 2)
            inter = np.array([new @ old] * 2)
            for x, y in product(bins, repeat=2):
                if x[0] != 0 or x[2] == 0:
                    continue
                tests = []
                for (i, j), (k, extra), b in product(bins[x], bins[y], [0, 1]):
                    before = i + k + b * extra
                    area = sum(x[:2]) + sum(y[:2]) + b * sum(y[2:])
                    tests.append(i == 0 and j > 0 and j * (g2.sum() + area) < before * sum(x[2:]))
                args = np.array([x, y]).T
                cert = invariant_alternative(g, g2, inter, *args, pixels=len(old))
                self.assertEqual(cert[0], all(tests))
                saw_positive = saw_positive or cert[0]
        self.assertTrue(saw_positive)


if __name__ == "__main__":
    unittest.main()
