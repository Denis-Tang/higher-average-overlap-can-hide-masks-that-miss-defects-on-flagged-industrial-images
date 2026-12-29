"""Small finite enumeration checks. No image/model calls."""
from itertools import combinations,combinations_with_replacement

import numpy as np
import unittest

from declines import cell_ceiling,loss


class CheckDrop(unittest.TestCase):
    def test_arbitrary_cells(self):
        # Unequal footprints, tied cells, cells with mixed labels and empty predictions.
        types=[(a,t) for a in range(1,4) for t in range(a+1)]
        for n in range(1,6):
            for cells in combinations_with_replacement(types,n):
                a,t=np.asarray(cells).T
                g=t.sum()
                if not g:
                    continue
                pairs,c=np.unique(cells,axis=0,return_counts=True)
                num,den=cell_ceiling(*pairs.T,c,np.arange(n+1))
                for k in range(n+1):
                    vals=[2*t[list(z)].sum()/(g+a[list(z)].sum()) for z in combinations(range(n),k)]
                    self.assertEqual(float(num[k]/den[k]),max(vals))

    def test_nested_loss(self):
        # By symmetry let the first g positions be true, choose strict and every
        # nested expansion. Check whether retaining the strict mask changes loss.
        for n in range(1,8):
            masks=np.arange(2**n)[:,None]>>np.arange(n)&1
            p=masks.sum(1)
            for g in range(1,n+1):
                t=masks[:,:g].sum(1)
                y=2*t/(g+p)
                for i,z in enumerate(masks):
                    larger=np.all(masks>=z,axis=1)
                    d=loss(g,p[i],p[larger],t[i],t[larger])
                    for j,q in enumerate(p[larger]):
                        v=y[larger&(p==q)].max()
                        self.assertEqual(bool(d["forced"][j]),y[i]>v)
                        self.assertAlmostEqual(d["minimum"][j],max(0,y[i]-v))

    def test_fixed_middle(self):
        # If rank three is frozen, remaining true pixels first gives a
        # simultaneous optimizer, attainable at every looser count.
        for g in range(1,8):
            for p in range(8):
                for t in range(max(0,p+g-7),min(p,g)+1):
                    target=np.arange(7)<g
                    base=(np.arange(7)<t)|((np.arange(7)>=g)&(np.arange(7)<g+p-t))
                    self.assertEqual(int(base.sum()),p)
                    left=np.flatnonzero(~base)
                    counts=np.r_[t,t+target[left].cumsum()]
                    np.testing.assert_array_equal(counts,np.minimum(g,t+np.arange(8-p)))


if __name__=="__main__":
    unittest.main()
