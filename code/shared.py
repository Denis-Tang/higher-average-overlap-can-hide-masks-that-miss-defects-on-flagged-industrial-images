"""Observed common-alarm sample and a reproducible illustrative case."""
import numpy as np
import pandas as pd

from records import arms, weights, csvwrite


def agreement(x):
    m,b=x["M"],x["B0"]
    w=weights(m[m["gt"]>0])
    keep=(m.k>0)&(b.k>0)&(m["gt"]>0)
    d=m.loc[keep]
    out=d.index.to_frame(index=True)
    out["weight"]=w.loc[d.index]/w.loc[d.index].sum()
    out["ratio"]=np.maximum(d.k,b.k[keep])/np.minimum(d.k,b.k[keep])
    out["cal_pp"]=100*abs(d.dice-b.dice[keep])
    out["at_A_pp"]=100*abs(d.dice-x["D"].dice[keep])
    out["at_B_pp"]=100*abs(b.dice[keep]-x["BB"].dice[keep])
    out["fg_fraction"]=d["gt"]/d.pixels
    criteria=[]
    for key in ["ratio","cal_pp","fg_fraction"]:
        mass=out.groupby(key).weight.sum()
        criteria.append(out[key].map(mass.cumsum()-mass/2).to_numpy())
    score=np.abs(np.stack(criteria)-.5).sum(0)
    out["illustration"]=(score==score.min()).astype(int)
    assert out.illustration.sum()==1
    return out.reset_index(drop=True)


if __name__=="__main__":
    z=agreement(arms())
    csvwrite(z,"agreement")
    print(z.loc[z.illustration==1].to_string(index=False))
