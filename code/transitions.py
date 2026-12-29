"""Follow each defective image through alarm, contact and overlap transitions.
Positive entries and negative exits are contributions on the full denominator.
This is accounting on frozen predictions, not a causal or deployment model.
"""
from math import comb

import numpy as np
import pandas as pd

from effects import CONTRASTS
from identities import paired_ranks
from records import DATA, OUT, CATS, arms, csvwrite

ORDERED="loose-strict"


def pieces(p,u,q,t,g):
    """Rows are images, columns are possible threshold pairs or a single outcome."""
    x,y=p>0,q>0
    s,r=u>0,t>0
    assert not ((s&~x)|(r&~y)).any()
    assert (g>0).all()
    before=2*u/(g+p)
    after=2*t/(g+q)
    delta=after-before
    both=x&y
    retained=s&r
    # Symmetric product difference for 2 * intersection = Dice * (truth + prediction).
    div=g+(p+q)/2
    overlap=2*(t-u)/div
    area=-(before+after)*(q-p)/(2*div)
    np.testing.assert_allclose(delta,overlap+area,atol=2e-14)
    out=dict(entry=(~x&y),exit=(x&~y),both=both,silent=~(x|y),retained=retained,
             alarm=y.astype(int)-x,touch=r.astype(int)-s,new_touch=~s&r,lost_touch=s&~r,
             entry_touch=~x&r,exit_touch=s&~y,found=both&~s&r,missed=both&s&~r,
             entry_dice=(~x&y)*delta,exit_dice=(x&~y)*delta,both_dice=both*delta,
             found_dice=(both&~s&r)*delta,missed_dice=(both&s&~r)*delta,
             retained_dice=retained*delta,overlap_term=retained*overlap,area_term=retained*area,net=delta)
    np.testing.assert_allclose(out["entry_dice"]+out["exit_dice"]+out["both_dice"],delta)
    np.testing.assert_allclose(out["found_dice"]+out["missed_dice"]+out["retained_dice"],out["both_dice"])
    # At fixed new native count q, the attainable Dice ceiling V determines
    # precisely which individual successes must be lost at any fixed requirement.
    v=2*np.minimum(g,q)/(g+q)
    high_before=3*u>g+p
    high_after=3*t>g+q
    possible=(2*q>g)&(q<2*g)
    fixed_high_loss=high_before&~possible
    assert np.all(~high_after|possible)
    assert np.all((v+1e-14)>=after)
    out.update(loss=np.maximum(0,-delta),floor=np.maximum(0,before-v),
               high_before=high_before,high_after=high_after,
               high_gained=~high_before&high_after,high_lost=high_before&~high_after,
               high_floor=fixed_high_loss,high_oversize=high_before&(q>=2*g),
               high_undersize=high_before&(q>0)&(2*q<=g),high_silent=high_before&(q==0))
    return out


@np.errstate(divide="ignore",invalid="ignore")
def ratios(t):
    t=t.copy()
    for f in ["both","retained"]:
        t[f+"_conditional"]=t[f+"_dice"]/t[f]
    for field,a,b in [("floor_fraction","floor","loss"),("lost_forced","exit_touch","lost_touch"),
                      ("high_forced","high_floor","high_lost")]:
        t[field]=t[a]/t[b] if not np.isscalar(t[b]) or t[b] else np.nan
    return t*100


def paired(frame,order):
    # Bundle each image across its ten observations before resampling.
    frame=frame.groupby(level=["cat","pos"]).mean()
    if order is not None:
        frame=frame.loc[order]
    assert frame.index.is_unique
    rng=np.random.Generator(np.random.PCG64(20261228))
    boot=np.zeros((20000,len(frame.columns)))
    for cat in CATS:
        t=frame.loc[cat].to_numpy()
        n=len(t)
        boot+=rng.multinomial(n,np.full(n,1/n),size=len(boot))@t/(n*len(CATS))
    groups=frame.groupby(level="cat").mean()
    return groups,pd.DataFrame(boot,columns=groups.columns)


def signed_area(scores,mass):
    # Exact step integration up to floating point. Group equal ratios first.
    knots,which=np.unique(np.r_[0.,scores.ravel(),1.],return_inverse=True)
    dx=np.diff(knots)
    changes=np.bincount(which[1:-1],weights=mass.ravel(),minlength=len(knots))
    curve=np.cumsum(changes[::-1])[::-1][1:]
    return np.maximum(curve,0)@dx,np.minimum(curve,0)@dx


def success(name,index,order,g,p,u,direction,full):
    """Difference in proportions above each native Dice threshold t, including t=0."""
    a,b=(2*u).astype(np.int64),(p+g).astype(np.int64)
    assert ((a>=0)&(a<=b)).all() and abs(direction.sum())<1e-13
    # For D=a/b, exactly ceil(100*a/b) grid points 0, .01, ..., 1 lie below D.
    last=(100*a+b-1)//b
    diff=np.zeros((len(a),101))
    np.add.at(diff,(np.arange(len(a))[:,None],last),direction)
    # Include native IoU > 1/2 exactly (native Dice > 2/3). No grid-IoU substitution.
    table=np.c_[np.cumsum(diff[:,::-1],axis=1)[:,::-1]-diff,(3*a>2*b)@direction]
    frame=pd.DataFrame(table,index=index)
    assert np.allclose(frame[0],(a>0)@direction)
    assert np.allclose(frame[100],0)
    groups,boot=paired(frame,order)
    mid=100*groups.mean().to_numpy()
    assert abs(mid[0]-full.touch)<1e-9
    boot=100*boot.to_numpy()
    sd=boot.std(axis=0,ddof=1)
    # Standardized maximum, excluding points with effectively zero variation.
    z=np.divide(abs(boot-mid),sd,out=np.zeros_like(boot),where=sd>1e-12)
    dev=z.max(axis=1)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    r=100*(groups.sum()-groups)/7
    out=pd.DataFrame(dict(contrast=name,t=np.r_[np.arange(101)/100,2/3],pp=mid,lo=lo,hi=hi,sd=sd,
                     omit_min=r.min().to_numpy(),omit_max=r.max().to_numpy()))
    wt=1/(8*pd.Series(1,index=index).groupby(level="cat").transform("size").to_numpy())
    pos,neg=signed_area(a/b,100*wt[:,None]*direction)
    assert abs(pos+neg-full.net)<1e-9
    summary=dict(contrast=name,net=full.net,positive_area=pos,negative_area=neg,
                 t0=mid[0],t05=mid[5],t10=mid[10],t50=mid[50],t_two_thirds=mid[101])
    details=(100*groups.T).reset_index(drop=True).assign(contrast=name,t=out.t)
    return out,summary,dev,details


def main():
    x=arms()
    m=x["M"]
    defect=(m["gt"]>0).to_numpy()
    g=m["gt"].to_numpy()[defect,None].astype(float)
    levels=np.load(DATA/"levels.npz",allow_pickle=False)["counts"].astype(float)
    i,j=np.array(list(paired_ranks())).T-2
    w=np.array([v/comb(78,39) for v in paired_ranks().values()])
    order=pd.MultiIndex.from_frame(pd.read_csv(DATA/"bootstrap_order.csv"))
    observed=pd.read_csv(OUT/"effects.csv").set_index("contrast")
    integral=pd.read_csv(OUT/"gate_summary.csv").query("scheme=='integrated' and scope=='all'").iloc[0]
    curves,areas,details=[],[],[]
    max_z=np.zeros(20000)
    allrows=[]
    ranges=[]
    for name in [ORDERED,*CONTRASTS]:
        if name==ORDERED:
            p,t=levels[defect,:,1:].transpose(2,0,1)
            a=pieces(p[:,i],t[:,i],p[:,j],t[:,j],g)
            scores={k:v@w for k,v in a.items()}
            alarm=(levels[~defect,:,0]>0).astype(float)
            far=(alarm[:,j]-alarm[:,i])@w
            direction=np.bincount(j,weights=w,minlength=40)-np.bincount(i,weights=w,minlength=40)
            grid=(p,t,direction)
        else:
            b,c=[x[d] for d in name.split("-")]
            p,u=c.loc[defect,["marked","tp"]].to_numpy(dtype=float).T
            q,t=b.loc[defect,["marked","tp"]].to_numpy(dtype=float).T
            scores=pieces(p,u,q,t,g[:,0])
            grid=(np.c_[p,q],np.c_[u,t],np.array([-1.,1.]))
            far=((b.k>0).astype(float)-(c.k>0).astype(float)).to_numpy()[~defect]
        cls,boot=paired(pd.DataFrame(scores,index=m.index[defect]),order)
        normals,nboot=paired(pd.DataFrame({"false_alarm":far},index=m.index[~defect]),None)
        cls=cls.join(normals)
        draws=ratios(boot.join(nboot))
        full=ratios(cls.mean())
        assert abs(full.net-(integral.total if name==ORDERED else observed.loc[name,"dice_pp"]))<1e-8
        assert abs(full.touch-(integral.extra_touch if name==ORDERED else observed.loc[name,"macro_hit_pp"]))<1e-8
        curve,area,z,detail=success(name,m.index[defect],order,g,*grid,full)
        assert abs(full.high_after-full.high_before-area['t_two_thirds'])<1e-10
        assert abs(full.high_floor-full.high_oversize-full.high_undersize-full.high_silent)<1e-10
        curves.append(curve)
        areas.append(area)
        details.append(detail)
        max_z=np.maximum(max_z,z)
        leave=ratios((cls.sum()-cls)/7)
        for field,val in full.items():
            a,b=draws[field].quantile([.025,.975]) if draws[field].notna().all() else (np.nan,np.nan)
            ranges.append(dict(contrast=name,measure=field,estimate=val,low=a,high=b,
                               omit_min=leave[field].min(),omit_max=leave[field].max()))
        for unit in [*CATS,"mvtec_ad","visa","all"]:
            sub=cls if unit=="all" else cls[cls.index.str.startswith(unit)]
            assert len(sub) in (1,4,8)
            allrows.append(dict(contrast=name,group=unit,**ratios(sub.mean()).to_dict()))
    s=pd.concat(curves,ignore_index=True)
    s["multiplier"]=np.quantile(max_z,.95)
    s["family_lo"]=s.pp-s.multiplier*s.sd
    s["family_hi"]=s.pp+s.multiplier*s.sd
    csvwrite(s.sort_values(["contrast","t"]),"success")
    csvwrite(pd.DataFrame(areas),"success_area")
    csvwrite(pd.concat(details,ignore_index=True).sort_values(["contrast","t"]),"success_categories")
    csvwrite(pd.DataFrame(allrows),"transitions")
    csvwrite(pd.DataFrame(ranges),"transition_ranges")


if __name__=="__main__":
    main()
