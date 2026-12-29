"""Check contact bookkeeping and exact integration on small distributions."""
from itertools import permutations, product
import unittest

import numpy as np

from transitions import pieces, signed_area
from cancellation import bounds


class TransitionAccounting(unittest.TestCase):
    def test_statuses(self):
        # All ordered mask pairs and all annotations on three pixels.
        for g in range(1,8):
            before,after=np.array(list(product(range(8),repeat=2))).T
            def counts(a):
                return np.array([int(i).bit_count() for i in a],dtype=float)
            gt=g.bit_count()
            r=pieces(counts(before),counts(before&g),counts(after),counts(after&g),np.array(gt))
            self.assertTrue((r["touch"]==r["new_touch"].astype(int)-r["lost_touch"]).all())
            self.assertTrue((r["alarm"]==r["entry"].astype(int)-r["exit"]).all())
            self.assertTrue((r["new_touch"]==(r["entry_touch"]|r["found"])).all())
            self.assertTrue((r["lost_touch"]==(r["exit_touch"]|r["missed"])).all())
            self.assertTrue((r["entry_dice"]>=0).all() and (r["exit_dice"]<=0).all())
            np.testing.assert_allclose(r["retained_dice"],r["overlap_term"]+r["area_term"],atol=1e-14)

            # At a fixed post-change area, enumerate all placements instead
            # of using the closed-form size criterion to decide feasibility.
            size=counts(after)
            feasible=np.array([np.any((size==s)&(3*counts(after&g)>gt+size)) for s in range(4)])
            expected=(3*counts(before&g)>gt+counts(before))&~feasible[size.astype(int)]
            self.assertTrue((expected==r["high_floor"]).all())
            self.assertTrue((expected==(r["high_silent"]|r["high_undersize"]|r["high_oversize"])).all())

    def test_marginal_bounds(self):
        # Equal atoms, tied knots and zero masks. The two endpoint couplings
        # simultaneously attain the bounds for contact, high success and Dice.
        for x,y in [([0,0,0,0],[1,1,1,1]),([1,1,1,1],[0,0,0,0]),
                    ([1,1,.5,0],[0,.75,1,2/3]),([2/3,.8,.8,.6],[.8,2/3,0,.5])]:
            x=np.array(x)
            n=len(x)
            a=np.r_[np.ones(n),np.zeros(n)]/n
            b=bounds(np.r_[x,y],a,a[::-1])
            real=[]
            for trial in permutations(y):
                z=np.array(trial)
                real.append([np.maximum(x-z,0).mean(),((x>0)&(z==0)).mean(),
                             ((x>2/3)&(z<=2/3)).mean()])
            np.testing.assert_allclose(b,[np.min(real,axis=0),np.max(real,axis=0)],atol=1e-14)

    def test_step_areas(self):
        # Tied zero and one scores, negative change in contact but positive mean.
        scores=np.array([0.,0.,.25,.25,1.,1.])
        mass=np.array([.25,.25,-.25,-.50,.5,-.25])
        pos,neg=signed_area(scores,mass)
        self.assertEqual(pos,.75*.25)
        self.assertEqual(neg,-.25*.50)
        self.assertEqual(pos+neg,scores@mass)


if __name__=="__main__":
    unittest.main()
