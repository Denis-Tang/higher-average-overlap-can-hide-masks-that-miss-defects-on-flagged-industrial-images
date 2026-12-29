"""Exact signs of one-image replacements in all two-policy mixtures.

The union of two lists at a cell need never be exported at image resolution.
We use a histogram of primitive signed (delta TP, delta FP) directions.
"""

from collections import Counter

import numpy as np


def extrema(t0, q0, directions, mass, requested):
    """For each requested direction, return lower and upper sign numerators.

    t0 and q0 are pooled TP and union before any replacements. Repeated
    collinear changes can be grouped with their positive integer weights.
    Python integers keep the sign exact even for reweighted counts.
    """
    library = [(int(a) * int(m), int(b) * int(m)) for (a, b), m in zip(directions, mass)]
    output = []
    for i in requested:
        d, e = map(int, directions[i])
        base = d * int(q0) - e * int(t0)
        cross = [d * b - e * a for a, b in library]
        output.append((base + sum(min(0, v) for v in cross), base + sum(max(0, v) for v in cross)))
    return output


def universal(t0, q0, directions, mass, gains, losses):
    """Only strict disagreement counts. A zero lower or upper endpoint is a tie."""
    indices = np.flatnonzero((gains + losses) > 0)
    sides = np.zeros((len(gains), 2), dtype=np.int8)
    for i, (lo, hi) in zip(indices, extrema(t0, q0, directions, mass, indices)):
        sides[i] = (np.sign(lo), np.sign(hi))
    return sides


def histogram(t, f, newer_t, newer_f, old_hit, new_hit, labels=None):
    """Compress co-directed changes and aggregate transition counts.

    With labels provided, scale all TP and defect-image FP by n_good and
    normal-image FP by n_bad. This represents J_1/2 with integer arithmetic.
    'same' means both outputs are nonempty on that one changed image.
    """
    dt = newer_t.astype(np.int64) - t
    df = newer_f.astype(np.int64) - f
    if labels is not None:
        dt *= (~labels).sum()
        df *= np.where(labels, (~labels).sum(), labels.sum())
    size = np.gcd(abs(dt), abs(df))
    denom = np.maximum(size, 1)
    u = np.column_stack((dt // denom, df // denom))
    unique, idx = np.unique(u, axis=0, return_inverse=True)
    idx = idx.ravel()
    gain, loss = ~old_hit & new_hit, old_hit & ~new_hit
    same = ((t + f) > 0) & ((newer_t + newer_f) > 0)
    a, b = (t > 0), (newer_t > 0)
    cols = dict(
        cases=np.ones(len(t), int),
        mass=size,
        gain=gain,
        loss=loss,
        gain_same=gain & same,
        loss_same=loss & same,
        gain_mass=size * gain,
        loss_mass=size * loss,
        gain_grid=gain & ~a & b,
        loss_grid=loss & a & ~b,
    )
    grouped = {}
    for name, vals in cols.items():
        grouped[name] = np.zeros(len(unique), np.int64)
        np.add.at(grouped[name], idx, vals.astype(np.int64))
    rows = [
        dict(dt=int(v), df=int(w), **{k: int(x[i]) for k, x in grouped.items()})
        for i, (v, w) in enumerate(unique)
    ]
    return rows, idx


def paired_changes(t, f, newer_t, newer_f, gt, old_hit, new_hit, labels=None):
    """Return the histogram, gains always lowering IoU and losses always raising it.

    Provide one paired category and draw in identical image order. Use integer
    count arrays and boolean hit indicators. Optional boolean labels select the
    equal-population weighting, with True indicating defective images.
    """
    if gt.sum() <= 0:
        raise ValueError("The group must contain positive reference area.")
    if labels is not None and (labels.all() or not labels.any()):
        raise ValueError("Equal-population weighting requires both image populations.")
    h, idx = histogram(t, f, newer_t, newer_f, old_hit, new_hit, labels)
    if labels is None:
        T, Q = int(t.sum()), int(gt.sum() + f.sum())
    else:
        m = int((~labels).sum())
        T = int(t.sum()) * m
        Q = int(gt.sum() + f[labels].sum()) * m + int(f[~labels].sum()) * int(labels.sum())
    directions = [(row["dt"], row["df"]) for row in h]
    mass = [row["mass"] for row in h]
    sides = universal(
        T, Q, directions, mass, np.array([r["gain"] for r in h]), np.array([r["loss"] for r in h])
    )
    gain = ~old_hit & new_hit & (sides[idx, 1] < 0)
    loss = old_hit & ~new_hit & (sides[idx, 0] > 0)
    return h, gain, loss


def footprint(gt, tp, event, uniform, tag):
    """Working-grid area and coverage on the hit side of a paired transition."""
    assert not np.any(uniform & ~event)
    output = {}
    for group, subset in [("all", event), ("uniform", uniform)]:
        g, t = gt[subset], tp[subset]
        counts = dict(
            gt=g.sum(),
            tp=t.sum(),
            one=(t == 1).sum(),
            above_half=(2 * t > g).sum(),
            at_least_25=(t >= 25).sum(),
        )
        output.update({f"{tag}_{group}_{k}": int(v) for k, v in counts.items()})
    return output


def repeat_summary(key, counts):
    """Summarize repetition without exporting ordered positions or file names."""
    return [dict(**key, times=int(k), positions=int(v)) for k, v in sorted(Counter(counts).items())]
