"""Exact, non-stochastic checks of proofs. No model runs."""
from itertools import combinations, product
from collections import Counter
from math import comb
import unittest

import numpy as np

from limits import ceilings, top_means
from identities import envelope, budget, paired_ranks, survival, dice_range, crossed, nested_change


class Identities(unittest.TestCase):
    def test_hidden_membership(self):
        # Include an always empty case and one where the best sizes differ across chains.
        a=np.array([[[0,0],[0,0]],[[0,1],[2,4]],[[2,3],[1,3]],[[1,4],[0,4]]])
        w=np.array([.2,.8])
        bounds=ceilings(a,w)
        # Exhaust every common nonempty reference for the prefix construction.
        h=np.array([v for v in product([0,1],repeat=4) if any(v)])
        pred=(np.arange(4)<a[...,None]).astype(int)
        scores=(2*(pred@h.T)/(a[...,None]+h.sum(axis=1)))
        best=np.average(scores,axis=2,weights=w).mean(axis=1).max(axis=1)
        np.testing.assert_allclose(best,bounds[:,2])
        for k,b in enumerate(top_means(bounds)[:,2],start=1):
            self.assertAlmostEqual(b,max(best[list(j)].mean() for j in combinations(range(len(a)),k)))

    def test_allocations(self):
        for n in range(1,7):
            for r in range(1,n+1):
                total = comb(2*n,n)
                support = paired_ranks(n,r)
                found = Counter()
                values = [(v+1)//3 for v in range(1,2*n+1)]  # lower is earlier, ties present
                for left in combinations(range(1,2*n+1),n):
                    right = [x for x in range(1,2*n+1) if x not in left]
                    i,j = sorted((left[r-1],right[r-1]))
                    found[i,j]+=1
                    for z in set(values):
                        h=sum(v<=z for v in values)
                        self.assertEqual(h<i, z<values[i-1] and z<values[j-1])
                self.assertEqual(found,support)
                for k in range(r,n+r+1):
                    actual=sum(w*(int(i==k)+int(j==k)) for (i,j),w in found.items())
                    self.assertEqual(actual,2*comb(k-1,r-1)*comb(2*n-k,n-r))
                for h in range(2*n+1):
                    marginal = sum(w*(int(h<i)+int(h<j)) for (i,j),w in support.items())/(2*total)
                    self.assertAlmostEqual(marginal,survival(h,n,r))
        self.assertEqual(len(paired_ranks()),76)

    def test_target_envelope(self):
        # Up to relabelling, the four counts of set-membership cells determine P,Q.
        for N in range(1,9):
            for a,b,c in product(range(N+1),repeat=3):
                if a+b+c>N:
                    continue
                P = set(range(a+c))
                Q = set(range(a,a+c+b))
                for g in range(1,N+1):
                    feasible = []
                    for v in combinations(range(N),g):
                        dt=len(Q.intersection(v))-len(P.intersection(v))
                        y=2*len(Q.intersection(v))/(g+b+c)-2*len(P.intersection(v))/(g+a+c)
                        feasible.append(y)
                        if a==0:
                            self.assertAlmostEqual(y,nested_change(len(P.intersection(v)),c,dt,b,g))
                    lo,hi=dice_range(a+c,b+c,c,g,N)
                    self.assertAlmostEqual(float(lo),min(feasible))
                    self.assertAlmostEqual(float(hi),max(feasible))

    def test_crossed(self):
        for a,b,c,d in product((0,.1,.5,.9,1),repeat=4):
            u,v,w=crossed(a,b,c,d)
            self.assertAlmostEqual(max(abs(u),abs(w)),(abs(a-c)+abs(b-d))/2)
            self.assertAlmostEqual(max(abs(v),abs(w)),(abs(a-b)+abs(c-d))/2)
            self.assertAlmostEqual(u*u+v*v+w*w,4*np.var([a,b,c,d]))

    def test_chain(self):
        from itertools import combinations_with_replacement
        # Every chain up to permutation. Actual enumeration over all nonempty truths.
        for n in range(1,7):
            labels=np.array([[int(i in s) for i in range(n)]
                            for g in range(1,n+1) for s in combinations(range(n),g)])
            area=labels.sum(1)[:,None]
            for p in combinations_with_replacement(range(n+1),4):
                size=np.array([p])
                masks=np.arange(n)[None,:]<size.T
                common=labels@masks.T
                for w in (np.array([1,2,4,3])*.1,np.array([.5,0,0,.5])):
                    b,h=envelope(size,w)
                    self.assertAlmostEqual(float(b[0]),max((2*common/(area+size))@w))
                    self.assertAlmostEqual(float(h[0]),max(((3*common)>=(area+size))@w))
                    if w[1]==0 and p[0]>0:
                        self.assertAlmostEqual(b[0],(1+2*p[0]/(p[0]+p[-1]))/2)
                    budget(size,common[:1],area.ravel()[:1],w)

    def test_complete_loss(self):
        # g is total truth. t is the TP being lost. f is the original FP.
        for g in range(1,13):
            for t,f in product(range(1,g+1),range(13)):
                if t<f:  # impossible for own-image IoU >= 1/2
                    continue
                for other_tp in range(g-t+1):
                    for other_fp in range(8):
                        self.assertLess(other_tp/(g+other_fp),(other_tp+t)/(g+other_fp+f))


if __name__=="__main__":
    unittest.main()
