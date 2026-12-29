"""Identification with two binary reference masks on the same lattice.

Interval endpoints are attainable for unconstrained *nested sets* on each
image. They need not be attainable by area-filtered network predictions.
"""

import math

import numpy as np


def delta_interval(k, q, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi):
    """Sharp change in pooled IoU in percentage points, conditional on counts.

    k is alternative truth area + strict area. q is added area. x, y and
    z=x+y count positive pixels for the strict, added and enlarged sets.
    Achievable lower and upper edges at x are max(y_lo,z_lo-x) and
    min(y_hi,z_hi-x). Each is piecewise constant or has slope -1.
    """
    if q == 0:
        return 0.0, 0.0
    # On a constant-z piece the change is decreasing. On a constant-y
    # piece its derivative can switch once from positive to negative.
    candidates = {x_lo, x_hi, z_lo - y_lo, z_hi - y_hi}
    root = k - (q - y_hi) * (1 + math.sqrt(1 + q / k)) * k / q
    candidates.update([math.floor(root), math.ceil(root)])

    def delta(x, y):
        return 100 * (k * y - q * x) / ((k + q - x - y) * (k - x))

    xs = [int(x) for x in candidates if x_lo <= x <= x_hi]
    lower = min(delta(x, max(y_lo, z_lo - x)) for x in xs)
    upper = max(delta(x, min(y_hi, z_hi - x)) for x in xs)
    return lower, upper


def alternative_bounds(g, g2, inter, t, f, dt, df, pixels=224**2):
    """Return counts under the other annotation, given counts under the first.

    g, g2 are sizes of the two ground truths. inter is their intersection.
    (t, f) describes the strict prediction. (dt, df) is the increment.
    Each row below is split into old-positive and old-negative strata.
    """
    pos = np.stack((inter, g2 - inter))
    neg = np.stack((g - inter, pixels - g - g2 + inter))
    base, inc = np.stack((t, f)), np.stack((dt, df))
    assert np.all((base >= 0) & (inc >= 0) & (base + inc <= pos + neg))
    assert np.all((pos >= 0) & (neg >= 0))

    # Put base first in the old strata's new-negative slots, growth in
    # new-positive slots. Swap the two priorities for the opposite corner.
    x_lo = np.maximum(0, base - neg).sum()
    x_hi = np.minimum(base, pos).sum()
    y_lo = np.maximum(0, inc - neg).sum()
    y_hi = np.minimum(inc, pos).sum()
    z_lo = np.maximum(0, base + inc - neg).sum()
    z_hi = np.minimum(base + inc, pos).sum()
    k = int(g2.sum() + base.sum())
    q = int(inc.sum())
    low = int(y_lo) * k - q * int(x_hi)
    high = int(y_hi) * k - q * int(x_lo)

    # A first hit requires the base to miss and the increment to hit.
    could_hit = np.any((base > 0) & (pos > 0), axis=0)
    must_hit_after = np.any(base + inc > neg, axis=0)
    could_miss = np.all(base <= neg, axis=0)
    could_add = np.any((inc > 0) & (pos > 0), axis=0)
    rescued_lo = int(np.sum(~could_hit & must_hit_after))
    rescued_hi = int(np.sum(could_miss & could_add))
    assert low <= high and rescued_lo <= rescued_hi
    return dict(
        alt_G=int(g2.sum()),
        x_lo=int(x_lo),
        x_hi=int(x_hi),
        y_lo=int(y_lo),
        y_hi=int(y_hi),
        z_lo=int(z_lo),
        z_hi=int(z_hi),
        sign_lo=int(np.sign(low)),
        sign_hi=int(np.sign(high)),
        recovery_lo=rescued_lo,
        recovery_hi=rescued_hi,
    )


def invariant_alternative(g, g2, inter, t, f, dt, df, pixels=224**2):
    """Which old first hits are forced conflicts on the alternative reference?

    The prediction is fixed between references. Subject to nesting and counts,
    optimize over both its unknown placement and all other image choices.
    """
    pos = np.stack((inter, g2 - inter))
    neg = np.stack((g - inter, pixels - g - g2 + inter))
    base, inc = np.stack((t, f)), np.stack((dt, df))
    x_lo = np.maximum(0, base - neg).sum(0)
    z_lo = np.maximum(0, base + inc - neg).sum(0)
    y_hi = np.minimum(inc, pos).sum(0)
    forced = ~np.any((base > 0) & (pos > 0), axis=0) & np.any(base + inc > neg, axis=0)
    old_area, growth = base.sum(0), inc.sum(0)
    keep = np.zeros(len(g), bool)
    for i in np.flatnonzero((t == 0) & (dt > 0) & forced):
        # For the focal image strict placement and maximal new TP are
        # jointly feasible. Select each remaining image independently.
        a = y_hi[i] * old_area - growth[i] * x_lo
        b = y_hi[i] * (old_area + growth) - growth[i] * z_lo
        b[i] = a[i]
        upper = int(y_hi[i]) * int(g2.sum()) + int(np.maximum(a, b).sum())
        keep[i] = upper < 0
    return keep
