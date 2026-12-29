"""What gross decline is visible if pairing information is progressively lost?

The scalar marginal distributions are frozen. Re-pairing is a mathematical
bound only. It is not the calibration design or a realizable image policy.
"""
from math import comb

import numpy as np
import pandas as pd

from identities import paired_ranks
from records import DATA, OUT, arms, csvwrite, weights


def bounds(scores,before,after):
    """Sharp lower and upper gross loss, allowing arbitrary fractional matching.

    Inputs are marginal masses at the same list of scores, normalized to a
    common total that includes the original weights of the group.
    """
    v,n=np.unique(np.r_[0.,scores.ravel(),1.],return_inverse=True)
    def survival(mass):
        p=np.bincount(n[1:-1],weights=mass.ravel(),minlength=len(v))
        return np.cumsum(p[::-1])[::-1][1:]
    x,y=survival(before),survival(after)
    curves=np.array([np.maximum(x-y,0),np.minimum(x,np.maximum(0,before.sum()-y))])
    j=np.searchsorted(v,2/3,side="right")-1
    return np.column_stack([curves@np.diff(v),curves[:,0],curves[:,j]])


def grouped(scores,wt,before,after,groups):
    a,b=wt*before,wt*after
    return np.sum([bounds(scores[ix],a[ix],b[ix]) for ix in groups],axis=0)


def main():
    ar=arms()
    m=ar["M"]
    bad=(m["gt"]>0).to_numpy()
    f=m[bad]
    wt=weights(f).to_numpy()[:,None]*100
    law=paired_ranks()
    i,j=np.array(list(law)).T-2
    w=np.array([n/comb(78,39) for n in law.values()])
    cat=f.groupby(level="cat").indices.values()
    image=f.groupby(level=["cat","pos"]).indices.values()
    maps=np.arange(len(f))[:,None]
    truth=f["gt"].to_numpy()[:,None]
    levels=np.load(DATA/"levels.npz",allow_pickle=False)["counts"][bad]
    ref=pd.read_csv(OUT/"transitions.csv").query("group=='all'").set_index("contrast")
    totals=pd.read_csv(OUT/"success_area.csv").set_index("contrast")
    rows=[]
    for name in ["loose-strict","C-M","T-M","D-M"]:
        r=ref.loc[name]
        if name=="loose-strict":
            p,u=levels[:,:,1:].astype(float).transpose(2,0,1)
            scores=2*u/(truth+p)
            before=np.bincount(i,weights=w,minlength=40)
            after=np.bincount(j,weights=w,minlength=40)
            np.testing.assert_array_equal(scores>2/3,3*u>truth+p)
        else:
            scores=np.column_stack([m.dice[bad],ar[name[0]].dice[bad]])
            before,after=np.eye(2)
        observed=np.array([r.loss,r.lost_touch,r.high_lost])
        last=np.zeros(3)
        prev=np.full(3,np.inf)
        for scope,ix in [("panel",[slice(None)]),("category",cat),("image",image),
                         ("image_draw",maps),("observed",None)]:
            if scope=="observed" or (scope=="image_draw" and name!="loose-strict"):
                out=upper=observed
            else:
                out,upper=grouped(scores,wt,before,after,ix)
            if scope=="panel":
                np.testing.assert_allclose(out[0],-totals.loc[name,"negative_area"],atol=2e-9)
            assert np.all(out>=last-1e-8) and np.all(out<=observed+1e-8)
            assert np.all(upper<=prev+1e-8) and np.all(upper>=observed-1e-8)
            prev=upper
            rows.append(dict(contrast=name,scope=scope,dice=out[0],contact=out[1],high=out[2],
                             max_dice=upper[0],max_contact=upper[1],max_high=upper[2],
                             deficit=observed[0]-out[0],share=100*out[0]/observed[0]))
            last=out
    summary=pd.DataFrame(rows)
    csvwrite(summary,"cancellation")
    print(summary.round(4).to_string(index=False))


if __name__=="__main__":
    main()
