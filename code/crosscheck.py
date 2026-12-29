"""Independent checks of the rank law and nine headline quantities per contrast.

Use label-by-label counting and the native IoU criterion directly. This path
does not import the analytic probability or transition implementations.
"""
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def rank_masses():
    # Each state records the two partial counts and their second occupied ranks.
    paths = Counter({(0, 0, None, None): 1})
    for rank in range(1, 79):
        new = Counter()
        for (na, nb, a, b), n in paths.items():
            if na < 39:
                new[na+1, nb, rank if na == 1 else a, b] += n
            if nb < 39:
                new[na, nb+1, a, rank if nb == 1 else b] += n
        paths = new
    hist = Counter()
    for (_, _, a, b), n in paths.items():
        hist[tuple(sorted((a, b)))] += n
    assert sum(hist.values()) == comb(78, 39) and len(hist) == 76
    return hist


def check_tradeoff(m, t):
    """Rebuild the three binary outcomes and find ties by direct score comparison."""
    def outcomes(x):
        return pd.DataFrame(dict(dice=2*x.tp/(x.marked+x['gt']),
                                 contact=x.tp.gt(0).astype(int),
                                 majority=(2*x.tp > x['gt']).astype(int),
                                 any_component=x.covered.gt(0).astype(int)))
    assert m.index.equals(t.index) and (m.k.gt(0) == t.k.gt(0)).all()
    diff = outcomes(t) - outcomes(m)
    cats = diff.index.get_level_values('cat')
    saved = pd.read_csv(ROOT / 'output/tables/tradeoff.csv')
    assert len(saved) == 9 and not saved.duplicated(['scope', 'measure']).any()
    for row in saved.itertuples():
        keep = np.ones(len(diff), bool) if row.scope == 'all' else cats.str.startswith(row.scope+'/')
        x = diff.loc[keep]
        d, z = x.dice.to_numpy(), x[row.measure].to_numpy()
        mass = 1/x.groupby(level='cat').dice.transform('size').to_numpy()
        mass /= mass.sum()
        def score(w):
            return mass @ ((1-w)*d + w*z)
        a, b = 0., 1.
        assert score(a) > 0 > score(b)
        for _ in range(48):
            mid = (a+b)/2
            if score(mid) > 0:
                a = mid
            else:
                b = mid
        np.testing.assert_allclose([mid, 100*score(.25)], [row.w, row.example_pp],
                                   atol=1e-10, rtol=0)
        if row.scope == 'all':
            print('Equal-image example (pp)', row.measure, 100*np.mean(.75*d+.25*z))
    print('Verified 9 crossings and 9 example differences from native counts.')


def check():
    obs = pd.read_csv(ROOT / 'data/development.csv.gz')
    defect = obs[obs['gt'] > 0]
    arms = {k: x.set_index(['cat', 'draw', 'pos']).sort_index()
            for k, x in defect.groupby('arm')}
    baseline = arms['M']
    check_tradeoff(baseline, arms['T'])
    g = baseline['gt'].to_numpy()
    cats = baseline.index.get_level_values('cat')
    counts = Counter(cats)
    weights = np.array([100 / (len(counts) * counts[k]) for k in cats])
    # The rank array follows the sorted index, including normal images.
    all_m = obs[obs.arm == 'M'].sort_values(['cat', 'draw', 'pos'])
    keep = all_m['gt'].to_numpy() > 0
    grid = np.load(ROOT / 'data/levels.npz')['counts'][keep].astype('int64')

    def quantify(old, new):
        k1, p, a = old.T
        k2, q, b = new.T
        x, y = 2*a / (p+g), 2*b / (q+g)
        high_x, high_y = 2*a > g+p-a, 2*b > g+q-b
        best = 2*np.minimum(q, g) / (q+g)
        values = [y-x, (b > 0)*1. - (a > 0), high_y*1. - high_x,
                  high_x & ~high_y, high_x & ((q >= 2*g) | (2*q <= g)),
                  np.maximum(x-y, 0), np.maximum(x-best, 0),
                  (k1 == 0)*y, ((k2 > 0) & (k1 > 0))*(y-x)]
        return np.array(values) @ weights

    hist = rank_masses()
    total = sum(hist.values())
    results = {'loose-strict': sum((n/total)*quantify(grid[:, i-2], grid[:, j-2])
                                   for (i, j), n in hist.items())}
    fields = ['k', 'marked', 'tp']
    for key in ('T', 'C', 'D'):
        results[key+'-M'] = quantify(baseline[fields].to_numpy(), arms[key][fields].to_numpy())

    table = pd.read_csv(ROOT / 'output/tables/transitions.csv')
    table = table[table.group == 'all'].set_index('contrast')
    table['strict_net'] = table.high_after - table.high_before
    cols = 'net touch strict_net high_lost high_floor loss floor entry_dice both_dice'.split()
    ref = table.loc[list(results), cols].to_numpy()
    actual = np.vstack(list(results.values()))
    np.testing.assert_allclose(actual, ref, atol=1e-9, rtol=0)
    print('Cross-check', total, 'label assignments, 36 entries, largest absolute pp error',
          np.max(np.abs(actual-ref)))


if __name__ == '__main__':
    check()
