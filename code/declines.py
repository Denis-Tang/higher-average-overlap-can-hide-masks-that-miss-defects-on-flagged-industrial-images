"""How much of a strict-side score loss can no placement at the looser size avoid?

All inequalities compare archived observations or bounds. Neither masks nor
predictions are proposed for deployment. Units of the raw arrays are fractions.
"""
from math import comb

import numpy as np
import pandas as pd

from identities import paired_ranks
from records import CATS,DATA,KEYS,arms,weights,csvwrite,subgroups


def cell_ceiling(a,t,n,k):
    """Exact optimum over k arbitrary grid cells with unequal native weights.

    Arrays a, t, n give the native area, true area and multiplicity of each
    cell type. Return a numerator and a denominator. Use integer comparisons
    for all selections and termination, including zero Dice and boundary ties.
    """
    a,t,n,k=[np.asarray(x,dtype=np.int64) for x in (a,t,n,k)]
    g=t@n
    assert g>0 and (a>=t).all() and (t>=0).all() and (n>0).all()
    assert k.min()>=0 and k.max()<=n.sum()
    # Largest cross-product is at most 4 times the squared native lattice size.
    assert int(a@n)**2*4<np.iinfo(np.int64).max
    shape=k.shape
    k=k.ravel()
    num,den=np.zeros_like(k),np.ones_like(k)
    active=np.arange(len(k))
    while len(active):
        # At value num / den, solve the additive problem exactly by sorting.
        adj=2*den[active,None]*t-num[active,None]*a
        order=np.argsort(-adj,axis=1,kind="stable")
        ct=n[order]
        take=np.minimum(ct,np.maximum(0,k[active,None]-np.cumsum(ct,axis=1)+ct))
        newnum=2*(take*t[order]).sum(1)
        newden=g+(take*a[order]).sum(1)
        improvement=newnum*den[active]-newden*num[active]
        assert (improvement>=0).all()
        num[active],den[active]=newnum,newden
        active=active[improvement>0]
    return num.reshape(shape),den.reshape(shape)


def bound_grid(m,k):
    cell=pd.read_csv(DATA/"cells.csv.gz").set_index(["cat","pos"])
    numer,denom=np.zeros_like(k),np.zeros_like(k)
    parts=m.groupby(level=["cat","pos"]).indices
    for key,a in cell.groupby(level=["cat","pos"]):
        a=a[["area","tp","count"]].to_numpy(dtype=np.int64)
        idx=parts[key]
        assert len(idx)==10 and (a[:,1]@a[:,2]==m["gt"].to_numpy()[idx]).all()
        assert (a[:,0]@a[:,2]==m.pixels.to_numpy()[idx]).all()
        u,which=np.unique(k[idx].ravel(),return_inverse=True)
        num,den=cell_ceiling(*a.T,u)
        numer[idx]=num[which].reshape(k[idx].shape)
        denom[idx]=den[which].reshape(k[idx].shape)
    assert (denom>0).all()
    return numer,denom


def loss(g,p,q,u,t):
    """Native or single-grid notation. Positive strict area defines joint alerts."""
    assert ((q>=p)&(u<=t)&(t<=g)&(t-u<=q-p)).all()
    both=p>0
    new=~both&(q>0)
    before=2*u/(g+p)
    after=2*t/(g+q)
    diff=after-before
    drops=u*(g+q)>t*(g+p)
    unavoidable=u*(g+q)>np.minimum(q,g)*(g+p)
    assert np.array_equal(unavoidable,u*(g+q)>g*(g+p))
    assert not (unavoidable&~drops).any()
    ideal=2*np.minimum(q,g)/(q+g)
    assert (after<=ideal+1e-14).all()
    return dict(common=both,entry=new,increment=new*after,common_shift=both*diff,
                net=diff,gains=both*np.maximum(0,diff),losses=np.maximum(0,-diff),
                declines=drops,forced=unavoidable,minimum=np.maximum(0,before-ideal),
                ceiling_shift=both*(ideal-before),enlarged=both&(q>p))


@np.errstate(divide='ignore',invalid='ignore')
def summaries(t):
    """t is a table or row of *unconditional* expectations, each on [−1,1]."""
    f=t.copy()
    for s in t.keys():
        if s not in ("common","entry","increment","common_shift","net"):
            f[s]=t[s]/t["common"]
    f["conditional"]=t["common_shift"]/t["common"]
    f["forced_fraction"]=t["forced"]/t["declines"]
    f["loss_fraction"]=t["minimum"]/t["losses"]
    if "cell_minimum" in t:
        f["cell_fraction"]=t["cell_minimum"]/t["losses"]
        f["chain_fraction"]=t["chain_minimum"]/t["losses"]
    return 100*f


def average(frame,wt,sel):
    return pd.Series(np.average(frame.to_numpy()[sel],axis=0,weights=wt[sel]),index=frame.columns)


def historical():
    df=pd.read_csv(DATA/"historic_pairs.csv.gz")
    by=["source","model","bb"]
    vanished=df.groupby(by).g.apply(lambda z:(z==0).sum())
    # A vanishing grid reference does not define this image-specific question.
    df=df.loc[df.g>0].copy()
    g,p,q,u,t=df[["g","p0","p1","t0","t1"]].to_numpy(dtype=np.int64).T
    d=loss(g,p,q,u,t)
    vals=pd.DataFrame(d,index=df.index).astype(float)
    # Each category-seed is an equally weighted unit. Condition only after averaging.
    unit=vals.groupby([df[s] for s in by+["cat","seed"]]).mean()
    summary=summaries(unit.groupby(level=by).mean())
    summary.insert(0,"n_units",unit.groupby(level=by).size())
    summary.insert(1,"excluded",vanished)
    summary.insert(2,"n",df.groupby(by).size())
    summary.insert(3,"n_common",vals.common.groupby([df[s] for s in by]).sum().astype(int))
    csvwrite(summary.reset_index(),"historical_loss")
    csvwrite(unit.reset_index(),"historical_loss_unit")
    print(summary[["n","n_common","conditional","losses","loss_fraction"]].round(3))


def image_resample(m,f):
    # Resample a named image once per replicate with all ranks and allocations.
    b=f.set_index(m.index).groupby(level=["cat","pos"]).mean()
    rng=np.random.Generator(np.random.PCG64(20261228))
    order=pd.read_csv(DATA/"bootstrap_order.csv")
    b=b.loc[pd.MultiIndex.from_frame(order)]
    res=[]
    for cat in CATS:
        vals=b.loc[cat].to_numpy()
        n=len(vals)
        res.append(rng.multinomial(n,np.full(n,1/n),size=20000)@vals/n)
    res=np.array(res)
    point=b.groupby(level="cat").mean()
    rows=[]
    for name,idx in [("all",slice(None)),("mvtec_ad",slice(4)),("visa",slice(4,8))]:
        p=point.iloc[idx]
        estimate=summaries(p.mean())
        boot=summaries(pd.DataFrame(res[idx].mean(0),columns=b.columns))
        delete=summaries((p.sum()-p)/(len(p)-1))
        assert not boot.isna().any().any()
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j,z in enumerate(estimate.index):
            rows.append(dict(domain=name,metric=z,estimate=estimate[z],lo=lo[j],hi=hi[j],
                             omit_min=delete[z].min(),omit_max=delete[z].max()))
    csvwrite(pd.DataFrame(rows),"loss_ranges")
    csvwrite(b.reset_index(),"loss_images")



def scale_diagnostics(x,m,k,p,t,g,chosen,ij,prob):
    """Separate measurement-grid changes from changes of the threshold contrast."""
    grid_tp=np.load(DATA/"grid_levels.npz",allow_pickle=False)["tp"].astype("int64")
    assert grid_tp.shape==(len(m),40,2)
    raw=x["T"].loc[m.index]
    fallback=raw.tight_fallback.to_numpy().astype(bool)
    assert fallback.sum()==227 and (m.k[fallback]>0).all()
    # Raw peak versus component: do not treat a reverted mask as an actual
    # peak-threshold alarm. In the stored T policy these 227 cases contribute 0.
    rows=np.arange(len(m))
    idx=rows,chosen[:,0]
    measures=[]
    wt=weights(m).to_numpy()
    for scale,size,count,overlap,area_key,hit_key in [
            ("native",g,p,t,"marked","tp"),
            ("pillow_grid",m.grid.to_numpy()[:,None],k,grid_tp[:,:,0],"k","tp1"),
            ("opencv_grid",m.alt.to_numpy()[:,None],k,grid_tp[:,:,1],"k","tp2")]:
        assert (size>0).all()
        src=raw[area_key].to_numpy(dtype=np.int64)
        inter=raw[hit_key].to_numpy(dtype=np.int64)
        assert (src[fallback]==count[idx][fallback]).all()
        assert (inter[fallback]==overlap[idx][fallback]).all()
        for scheme in ("integrated","observed","T_to_M","peak_to_component"):
            if scheme=="integrated":
                i,j=ij
                val=loss(size,count[:,i],count[:,j],overlap[:,i],overlap[:,j])
                f=pd.DataFrame({col:z@prob for col,z in val.items()})
            else:
                if scheme=="observed":
                    i,j=(rows,chosen.min(axis=1)),(rows,chosen.max(axis=1))
                    val=loss(size[:,0],count[i],count[j],overlap[i],overlap[j])
                else:
                    # The unrescued policy is determined from the stored empty flag.
                    active=~fallback if scheme=="peak_to_component" else 1
                    val=loss(size[:,0],src*active,count[idx],inter*active,overlap[idx])
                f=pd.DataFrame(val).astype(float)
            for scope,name,sel in subgroups(m):
                measures.append(dict(scale=scale,scheme=scheme,scope=scope,name=name,
                                     **summaries(average(f,wt,sel))))
    tab=pd.DataFrame(measures)
    csvwrite(tab,"loss_scales")
    print(tab.loc[tab.scope=="all",["scheme","scale","common","net","conditional","loss_fraction"]].round(4))


def development():
    x=arms()
    m=x["M"]
    use=m["gt"]>0
    m=m[use]
    k,p,t=np.load(DATA/"levels.npz",allow_pickle=False)["counts"][use].transpose(2,0,1).astype("int64")
    wt=weights(m).to_numpy()
    g=m["gt"].to_numpy(dtype=np.int64)[:,None]
    n=m.pixels.to_numpy(dtype=np.int64)[:,None]
    assert (p<=n).all() and (p>=t).all() and np.array_equal(k>0,p>0)
    assert 4*int(n.max())**2<np.iinfo("int64").max
    num,den=bound_grid(m,k)
    assert (2*t*den<=num*(p+g)).all()
    cal=pd.read_csv(DATA/"thresholds.csv.gz").set_index(KEYS[:2])
    chosen=cal.loc[m.index.droplevel("pos"),["rank_A","rank_B"]].to_numpy()-2
    rows=np.arange(len(m))
    # Check the bound on each archived same-budget candidate at observed ranks.
    baselines=[]
    for arm,r in [("M",0),("D",0),("B0",1),("BB",1)]:
        a=x[arm][use]
        idx=rows,chosen[:,r]
        assert (a.k==k[idx]).all()
        assert (2*a.tp*den[idx]<=num[idx]*(a.marked+a["gt"])).all()
        best=num[idx]/den[idx]
        baselines.append(dict(arm=arm,observed=100*wt@a.dice,upper=100*wt@best,
                              gap=100*wt@(best-a.dice)))
    # Truth-aware upper envelopes within finite sets of *existing*, valid masks.
    for name,arms_list in [("M_or_D",["M","D"]),
            ("seven_saved",["M","D","AB","Fprime","union","C_at_M","remove_gain"])]:
        val=np.stack([x[arm].loc[use,"dice"].to_numpy() for arm in arms_list]).max(axis=0)
        ind=rows,chosen[:,0]
        assert (val<=num[ind]/den[ind]+1e-13).all()
        baselines.append(dict(arm=name,observed=100*wt@val,upper=100*wt@(num[ind]/den[ind]),
                              gap=100*wt@(num[ind]/den[ind]-val)))
    csvwrite(pd.DataFrame(baselines),"cell_limits")
    ij=np.array(list(paired_ranks())).T-2
    prob=np.array([c/comb(78,39) for c in paired_ranks().values()])
    scale_diagnostics(x,m,k,p,t,g,chosen,ij,prob)
    pair=np.sort(chosen,axis=1)
    output=[]
    for scheme in ("integrated","observed"):
        if scheme=="integrated":
            l=(slice(None),ij[0])
            h=(slice(None),ij[1])
            w=prob
        else:
            l=rows[:,None],pair[:,[0]]
            h=rows[:,None],pair[:,[1]]
            w=np.ones(1)
        d=loss(g,p[l],p[h],t[l],t[h])
        lower=2*t[l]/(g+p[l])
        both=d["common"]
        # Requiring containment of just the stricter endpoint cannot change
        # the minimum loss, but changes the best possible signed contrast.
        pair_ub=np.minimum(g,t[l]+p[h]-p[l])
        pair_best=2*pair_ub/(g+p[h])
        d["pair_best"]=both*(pair_best-lower)
        np.testing.assert_allclose(np.maximum(0,lower-pair_best),d["minimum"],atol=1e-14)
        # P_3 is the largest of all possible stricter masks. Hold P_2 and
        # P_3 fixed. For each loose area fill all remaining positives first
        # (maximum) or last (minimum). The chains attain these extremes jointly.
        ub=np.minimum(g,t[:,[1]]+p[h]-p[:,[1]])
        lb=np.maximum(t[:,[1]],g+p[h]-n)
        assert ((lb<=t[h])&(t[h]<=ub)).all()
        d["chain_forced"]=t[l]*(g+p[h])>ub*(g+p[l])
        d["chain_minimum"]=np.maximum(0,lower-2*ub/(g+p[h]))
        d["chain_best"]=both*(2*ub/(g+p[h])-lower)
        d["chain_worst"]=both*(2*lb/(g+p[h])-lower)
        d["cell_forced"]=2*t[l]*den[h]>num[h]*(g+p[l])
        d["cell_minimum"]=np.maximum(0,lower-num[h]/den[h])
        d["cell_best"]=both*(num[h]/den[h]-lower)
        d["cell_not_area"]=d["cell_forced"]&~d["forced"]
        d["area_not_cell"]=d["forced"]&~d["cell_forced"]
        # A rising or falling *ceiling* need not predict the actual sign.
        d["falling_cap"]=both&(p[l]*p[h]>g*g)&(p[h]>p[l])
        d["loss_falling"]=d["falling_cap"]&d["declines"]
        d["gain_falling"]=d["falling_cap"]&(t[l]*(g+p[h])<t[h]*(g+p[l]))
        assert not ((d["cell_forced"]|d["chain_forced"])&~d["declines"]).any()
        assert (d["chain_minimum"]+1e-13>=d["minimum"]).all()
        assert (d["losses"]+1e-13>=np.maximum(d["chain_minimum"],d["cell_minimum"])).all()
        f=pd.DataFrame({col:z@w for col,z in d.items()})
        assert np.allclose(f.losses+f.common_shift,f.gains)
        if scheme=="integrated":
            image_resample(m,f)
            # Inspect mathematical tails and the observed mask-size distribution.
            tests={"j_le_6":ij[1]<=4,"j_le_10":ij[1]<=8,"j_gt_10":ij[1]>8,
                   "i_2":ij[0]==0,"i_3":ij[0]==1,"q_le_2g":p[h]<=2*g,"q_gt_2g":p[h]>2*g,
                   "q_le_4g":p[h]<=4*g,"q_gt_4g":p[h]>4*g,"p_le_g":p[l]<=g,"p_gt_g":p[l]>g,
                   "p_le_2g":p[l]<=2*g,"p_gt_2g":p[l]>2*g,
                   "g_grid_25_or_less":m.grid.to_numpy()[:,None]<=25,
                   "g_grid_above_25":m.grid.to_numpy()[:,None]>25}
            extra=[]
            for label,sel in tests.items():
                vals=pd.Series({col:wt@((z*sel)@w) for col,z in d.items()})
                extra.append(dict(group=label,common_weight=100*vals.common/(wt@f.common),
                                  share_drops=100*vals.losses/(wt@f.losses),
                                  share_floor=100*vals.minimum/(wt@f.minimum),**summaries(vals)))
            csvwrite(pd.DataFrame(extra),"loss_sensitivity")
        for scope,name,sel in subgroups(m,True):
            output.append(dict(scheme=scheme,scope=scope,name=name,**summaries(average(f,wt,sel))))
    out=pd.DataFrame(output)
    csvwrite(out,"loss_budget")
    print(out[out.scope=="all"].set_index("scheme").T.to_string())


if __name__=="__main__":
    historical()
    development()
