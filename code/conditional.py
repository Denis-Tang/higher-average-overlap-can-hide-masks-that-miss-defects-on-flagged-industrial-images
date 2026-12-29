"""Condition on equal observed alarm counts within a category and allocation.

This retrospective selection uses the frozen test outcomes. No new threshold
is fitted and conditional estimates cannot be used to choose a policy.
"""
from math import comb

import numpy as np
import pandas as pd

from records import DATA, OUT, arms, csvwrite
from identities import paired_ranks


def counts(m):
    # On reference-free normal images tp is unrecorded and not used. Only
    # k enters the normal alarm counts. Never impute an annotated image.
    assert m.tp.isna().equals(m["gt"].eq(0)) and not m[["k","marked"]].isna().any().any()
    return m[["k","marked","tp"]].fillna({"tp":0}).to_numpy(dtype="int64")[:,None,:]


def unit(truth,before,after):
    """One common pair of cutoffs per category and allocation at a time."""
    b,p,u=before.transpose(2,0,1)
    a,q,t=after.transpose(2,0,1)
    assert np.array_equal(b>0,p>0) and np.array_equal(a>0,q>0)
    bad=truth>0
    g=truth[bad,None]
    def change(first,second):
        return second.astype(float)-first
    net_normal=change(b[~bad]>0,a[~bad]>0)
    net_defect=change(b[bad]>0,a[bad]>0)
    old=2*u[bad]/(p[bad]+g)
    new=2*t[bad]/(q[bad]+g)
    return pd.DataFrame(dict(
        normal_delta=net_normal.sum(axis=0),bad_delta=net_defect.sum(axis=0),
        normal_flips=abs(net_normal).sum(axis=0),bad_flips=abs(net_defect).sum(axis=0),
        false_alarm=100*net_normal.mean(axis=0),
        alarm=100*net_defect.mean(axis=0),net=100*(new-old).mean(axis=0),
        touch=100*change(u[bad]>0,t[bad]>0).mean(axis=0),
        high=100*change(3*u[bad]>p[bad]+g,3*t[bad]>q[bad]+g).mean(axis=0),
        lost=100*((u[bad]>0)&(t[bad]==0)).mean(axis=0),
        gained=100*((u[bad]==0)&(t[bad]>0)).mean(axis=0),
        gross=100*np.maximum(0,old-new).mean(axis=0)))


def main():
    ar=arms()
    m=ar["M"]
    levels=np.load(DATA/"levels.npz",allow_pickle=False)["counts"].astype("int64")
    law=paired_ranks()
    i,j=np.array(list(law)).T-2
    w=np.array([n/comb(78,39) for n in law.values()])
    raw=[]
    for (cat,draw),ix in m.groupby(level=["cat","draw"]).indices.items():
        truth=m.iloc[ix]["gt"].to_numpy()
        b=counts(m.iloc[ix])
        for name in ["loose-strict","C-M","T-M","D-M"]:
            if name=="loose-strict":
                lv=levels[ix]
                a=unit(truth,lv[:,i,:],lv[:,j,:])
                assert (a.normal_delta==a.normal_flips).all() and (a.bad_delta==a.bad_flips).all()
                a["strict_rank"]=i+2
                a["loose_rank"]=j+2
                a["mass"]=w/80
            else:
                a=unit(truth,b,counts(ar[name[0]].iloc[ix]))
                a["mass"]=1/80
            a["cat"]=cat
            a["draw"]=draw
            a["contrast"]=name
            raw.append(a)
    cases=pd.concat(raw,ignore_index=True)
    csvwrite(cases,"alarm_condition_units")
    stats=["false_alarm","alarm","net","touch","high","lost","gained","gross"]
    rows=[]
    ref=pd.read_csv(OUT/"transitions.csv").query("group=='all'").set_index("contrast")
    for name,f in cases.groupby("contrast"):
        np.testing.assert_allclose(f.mass.sum(),1)
        same=f.normal_delta==0
        both=same&(f.bad_delta==0)
        for tag,flag in [("all",f.mass>0),("same_normal_count",same),
                         ("same_both_counts",both),("same_decisions",both&(f.bad_flips==0)&(f.normal_flips==0))]:
            a=f[flag]
            mass=a.mass.sum()
            if len(a):
                d=dict(zip(stats,np.average(a[stats],weights=a.mass,axis=0)))
                assert abs(d["touch"]+d["lost"]-d["gained"])<1e-10
                w=a.groupby("cat").mass.sum()/mass
                d["top_category"]=w.idxmax()
                d["top_share"]=w.max()
                d["class_equal_net"]=sum(np.average(g.net,weights=g.mass) for _,g in a.groupby("cat"))/len(w)
                if tag=="all":
                    row=ref.loc[name]
                    for key in stats[:4]:
                        np.testing.assert_allclose(row[key],d[key],atol=1e-8)
                    np.testing.assert_allclose(row.high_after-row.high_before,d["high"],atol=1e-8)
            else:
                d={}
            rows.append(dict(contrast=name,restriction=tag,weight=mass,categories=a.cat.nunique(),
                             units=a.groupby(["cat","draw"]).ngroups,**d))
    tab=pd.DataFrame(rows)
    csvwrite(tab,"alarm_condition")
    print(tab[["contrast","restriction","weight","categories","units","net","touch","high","top_share"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
