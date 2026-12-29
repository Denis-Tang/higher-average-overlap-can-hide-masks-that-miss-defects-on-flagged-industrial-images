"""Exhaustive guards for optimization, including non-nested masks and nonuniform cells."""
from itertools import combinations, product
import unittest
import numpy as np
import pandas as pd
from geometry_analysis import optimize, utility, optimal_tie, equality


class Targets(unittest.TestCase):
    def test_complete_general(self):
        # All triples of predictions on 4 pixels, all nonempty truth sets.
        n=4
        masks=np.array(list(product([0,1],repeat=n)),int)
        G=masks[1:]
        sizes=G.sum(1)
        for picks in combinations(range(16+2),3):
            # Multisets of masks suffice by exchangeability of draw order.
            preds=masks[np.array(picks)-np.arange(3)]
            p=preds.sum(1)[:,None]
            pattern,mass=np.unique(1-preds.T,axis=0,return_counts=True)
            keep=(pattern==0).any(1)
            pp,nn=pattern[keep],mass[keep]
            v=((2*preds@G.T)/(p+sizes[None,:])).mean(0)
            best,j,_,gap=optimize(pp,nn,p,np.array([1.]))
            self.assertAlmostEqual(best,v.max(),places=10)
            self.assertAlmostEqual(best,v[sizes==j].max(),places=10)
            self.assertLessEqual(gap,1.1e-10)
            for h in range(1,n+1):
                optimum=v[sizes==h].max()
                self.assertAlmostEqual(utility(pp,nn,p,h,np.array([1.]))[0],optimum)
                ceiling=(2*np.minimum(p,h)/(p+h)).mean()
                result=equality(pp,nn,p,np.array([1.]),h,n)
                self.assertEqual(result["compatible"],abs(optimum-ceiling)<1e-12)

    def test_unequal_chains(self):
        # Repeated patterns, scores tied across masks, and a zero-mass cutoff.
        r=np.array([[0,3],[1,0],[3,0],[2,1],[1,2]],int)
        sizes=np.array([138,112,43,251,65])
        p=(r[:,:,None]<=np.arange(3)[None,None,:]).transpose(1,2,0)@sizes
        for w in (np.array([.3,0,.7]),np.array([.25,.45,.3])):
            brute=max(utility(r,sizes,p,h,w)[0] for h in range(1,1+sum(sizes)))
            self.assertAlmostEqual(optimize(r,sizes,p,w)[0],brute,places=10)

    def test_ties(self):
        frame=pd.DataFrame(dict(a=[3,2,5,8],t=[1,1,3,0],n=[2,1,1,3],forced_p=10,forced_t=7))
        a=np.repeat(frame.a.to_numpy(),frame.n.to_numpy())
        t=np.repeat(frame.t.to_numpy(),frame.n.to_numpy())
        for k in range(1,len(a)):
            frame["need"]=k
            vals=[2*(t[list(s)].sum()+7)/(27+a[list(s)].sum()) for s in combinations(range(len(a)),k)]
            self.assertAlmostEqual(optimal_tie(frame,17,-1),min(vals))
            self.assertAlmostEqual(optimal_tie(frame,17,1),max(vals))


if __name__=="__main__":
    unittest.main()
