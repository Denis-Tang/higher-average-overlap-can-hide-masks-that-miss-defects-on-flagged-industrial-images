"""CPU reference for the two alarm rules. No learned model is needed.

A map is the final two-dimensional array after spatial post-processing.
This transparent implementation trades speed for a short specification.
"""

import math
from fractions import Fraction

import numpy as np
from scipy.ndimage import label


def opened(mask, area=25):
    """Eight-connected area opening with inclusive size cutoff."""
    components, _ = label(mask, structure=np.ones((3, 3)))
    keep = np.bincount(components.ravel()) >= area
    keep[0] = False
    return keep[components]


def level(score, area=25):
    """Largest inclusive superlevel that retains a component."""
    if score.ndim != 2 or not np.isfinite(score).all() or not 1 <= area <= score.size:
        raise ValueError("Need a finite map with enough pixels.")
    values = np.unique(score)
    lo, hi = 0, len(values)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if opened(score >= values[mid], area).any():
            lo = mid
        else:
            hi = mid
    return values[lo]


def threshold(scores, alpha="0.05"):
    """Conservative split rank. The prediction rule uses strict exceedance."""
    s = np.asarray(scores)
    risk = Fraction(str(alpha))
    if not 0 < risk < 1 or s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("Require scalar finite scores and risk in (0, 1).")
    k = math.ceil((len(s) + 1) * (1 - risk))
    return math.inf if k > len(s) else np.partition(s, k - 1)[k - 1]


def predict(scores, tau, area=25):
    return np.stack([opened(s > tau, area) for s in scores])


def witness():
    """Two positives and one blank normal. All calls are held fixed."""
    normal = np.zeros((10, 16), dtype=int)
    normal[2:7, 1:6], normal[8, 14] = 1, 2
    strict = threshold([normal.max()] * 19)
    loose = threshold([level(normal)] * 19)
    assert (strict, loose) == (2, 1)
    scores = np.zeros((3, *normal.shape), dtype=int)
    scores[:2, 2:7, 1:6] = 3
    scores[1, 2:7, 9:14] = 2
    truth = np.zeros_like(scores, dtype=bool)
    truth[0, 2:7, 1:6] = True
    truth[1, 3:5, 10:12] = True
    sets = [predict(scores, k) for k in (strict, loose)]
    for i, mask in enumerate(sets):
        assert mask.any((1, 2)).tolist() == [True, True, False]
        assert (mask & truth).sum() == (25, 29)[i]
        assert (mask | truth).sum() == (54, 75)[i]
    return truth, sets
