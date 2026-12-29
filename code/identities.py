"""Finite combinatorics and deterministic mask identities used in the manuscript."""
from math import comb

import numpy as np


def paired_ranks(n=39,r=2):
    """Labelled allocations of two disjoint equal blocks, sorted cutoff ranks.

    A random assignment of n items to block A is uniform on C(2n,n).
    Use a fixed ordering within ties, before assigning labels to ranks.
    """
    if not 1<=r<=n:
        raise ValueError("need 1 <= order statistic <= block size")
    counts = {}
    for i in range(r,2*r):
        for j in range(2*r,n+r+1):
            counts[i,j] = 2*comb(i-1,r-1)*comb(j-i-1,2*r-1-i)*comb(2*n-j,n-r)
    assert sum(counts.values())==comb(2*n,n)
    return counts


def survival(h,n=39,r=2):
    """A random half has fewer than r calibration scores >= a fixed test critical level."""
    return sum(comb(h,t)*comb(2*n-h,n-t) for t in range(min(r,h+1)))/comb(2*n,n)


def dice_range(p,q,c,g,N):
    """Sharp signed limits for Dice(Q)-Dice(P) over all targets of area g.

    p,q,c are prediction sizes and their intersection. No connectivity constraint
    on the target is imposed. Pixels are unit-mass on the lattice being assessed.
    """
    p,q,c,g,N = np.broadcast_arrays(p,q,c,g,N)
    assert np.all((g>0)&(g<=N)&(c>=0)&(c<=p)&(c<=q)&(p+q-c<=N))

    def maximum(a,b):
        pos = 2/(g+b)
        neg = -2/(g+a)
        first = np.minimum(g,b-c)
        last = np.maximum(0,g-(N-(a-c)))
        # Common cells follow B-only if beneficial and precede A-only if harmful.
        common = np.where(b<=a,np.minimum(c,np.maximum(0,g-(b-c))),
                          np.minimum(c,np.maximum(0,g-(N-a))))
        return pos*first + neg*last + (pos+neg)*common

    return -maximum(q,p),maximum(p,q)


def crossed(aa,ab,ba,bb):
    """Differences of row and column means, half difference of edge effects."""
    row = ((aa-ba)+(ab-bb))/2
    col = ((aa-ab)+(ba-bb))/2
    interaction = ((aa-ba)-(ab-bb))/2
    return row,col,interaction


def nested_change(t,p,dt,dp,g):
    """Loose minus strict. p and t are strict area and TP, dp and dt shell counts."""
    return (2*dt-(2*t/(g+p))*dp)/(g+p+dp)


def envelope(p,w):
    """Rows of areas, one distribution w (sum 1) on the columns.

    For a nested chain, returns the sharp maximum expected Dice and the
    sharp maximum probability of IoU>=1/2 over ONE arbitrary nonempty target.
    Optimizers for the two criteria can differ. With non-nested masks these
    are bounds only. No gt areas, predictions or labels are used as targets.
    """
    p=np.asarray(p,dtype=np.int64)
    w=np.asarray(w,dtype=float)
    assert p.ndim==2 and p.shape[1]==len(w) and (p>=0).all()
    assert np.isclose(w.sum(),1) and (w>=0).all()
    best=np.zeros(len(p))
    hit=np.zeros(len(p))
    for v in p.T:
        # The continuous Dice optimum occurs at an observed positive area.
        g=np.maximum(v,1)[:,None]
        best=np.maximum(best,(2*np.minimum(g,p)/(g+p))@w)
        # A maximum-depth integer is a left endpoint ceil(p/2).
        h=np.maximum((v+1)//2,1)[:,None]
        hit=np.maximum(hit,((2*p>=h)&(p<=2*h))@w)
    return best,hit


def budget(p,tp,g,w):
    """Exact partition of expected native Dice loss, rows are image x draws."""
    g=np.asarray(g)[:,None]
    assert (g>0).all() and np.all((tp>=0)&(tp<=np.minimum(g,p)))
    s=(p>0)@w
    b,h=envelope(p,w)
    c=(2*np.minimum(p,g)/(p+g))@w
    score=(2*tp/(p+g))@w
    parts=np.stack([1-s,s-b,b-c,c-score,score],axis=1)
    assert np.min(parts)>-1e-12 and np.allclose(parts.sum(1),1)
    return parts,h
