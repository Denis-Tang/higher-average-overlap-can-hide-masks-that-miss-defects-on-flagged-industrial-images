"""Finite laws on the archived order statistics. No inference or validation-set tuning."""
from math import comb
import numpy as np
import pandas as pd

from records import DATA, CATS, KEYS, arms, weights, csvwrite, subgroups, mean
from identities import paired_ranks, survival, budget, envelope

PARTS=["silent","spread","size","space","dice"]


def mixture(p,w,y):
    # Same test image across all ten libraries, one fixed annotation size.
    n=len(p)//10
    mix=p.reshape(10,n,-1).transpose(1,0,2).reshape(n,-1)
    best,hit=envelope(mix,np.tile(w,10)/10)
    upper=y.reshape(10,n,-1).mean(axis=0)
    assert np.all(best<=1-upper[:,0]-upper[:,1]+1e-12)
    assert np.all(best>=upper[:,3]+upper[:,4]-1e-12)
    return dict(draw_ideal=100*(1-upper[:,0]-upper[:,1]).mean(),
                mix_upper=100*best.mean(),mix_high=100*hit.mean(),
                known_size=100*(upper[:,3]+upper[:,4]).mean(),score=100*upper[:,4].mean())


def rank_law():
    pairs=paired_ranks()
    first,second=np.array(list(pairs)).T
    w=np.array([v/comb(78,39) for v in pairs.values()])
    data=pd.DataFrame(dict(i=first,j=second,count=[str(v) for v in pairs.values()],prob=w))
    csvwrite(data,"rank_pairs")
    a,b=first-2,second-2
    pi=np.bincount(np.r_[a,b],weights=np.r_[w,w])/2
    assert np.isclose(pi.sum(),1) and np.all(pi>0)
    out=[]
    for h in range(79):
        both=float(w[first>h].sum())
        one=float(w[(first<=h)&(second>h)].sum())
        marg=survival(h)
        assert np.isclose(marg,both+.5*one)
        out.append(dict(h=h,both=both,one=one,none=float(w[second<=h].sum()),marginal=marg))
    csvwrite(pd.DataFrame(out),"alarm_law")
    csvwrite(pd.DataFrame(dict(rank=np.arange(2,42),prob=pi)),"rank_marginal")
    return a,b,w,pi


def pair_totals(y,k,a,b,w):
    # Each atom (a,b) is applied to all images in its unit, never sampled per image.
    fired=k>0
    both=fired[:,a]
    one=~both & fired[:,b]
    delta=y[:,b]-y[:,a]
    amount=np.abs(delta)
    ratio=k[:,b]/np.maximum(k[:,a],1)
    mass=both@w
    out=pd.DataFrame(dict(both=mass,one=one@w,all_abs=amount@w,
                          loose_minus_strict=delta@w,common_abs=(amount*both)@w,
                          discord_abs=(amount*one)@w,
                          common_ss=((delta**2)*both)@w,discord_ss=((delta**2)*one)@w,
                          fixed_k=((ratio==1)&both)@w,over2=((ratio>2)&both)@w,
                          over4=((ratio>4)&both)@w,
                          incompatible=(((k[:,b]+1)//2>2*k[:,a])&both)@w,
                          pair_floor=(.5*(k[:,b]-k[:,a])/np.maximum(1,k[:,b]+k[:,a])*both)@w))
    assert np.allclose(out.all_abs,out.common_abs+out.discord_abs)
    return out


def integrate():
    x=arms()
    m=x["M"]
    B=x["B0"]
    profile=np.load(DATA/"levels.npz",allow_pickle=False)["counts"]
    t=pd.read_csv(DATA/"thresholds.csv.gz").set_index(KEYS[:2])
    assert t.index.equals(m.index.droplevel("pos").unique())
    assert np.all(np.diff(profile,axis=1)>=0)
    for branch,col in [(m,"rank_A"),(B,"rank_B")]:
        r=t.loc[branch.index.droplevel("pos"),col].to_numpy()-2
        ref=profile[np.arange(len(profile)),r]
        assert (ref==branch[["k","marked","tp"]].fillna(0).to_numpy()).all()
    a,b,w,pi=rank_law()
    use=(m["gt"]>0).to_numpy()
    z=m.loc[use]
    wt=weights(z).to_numpy()
    g=z["gt"].to_numpy()
    k,p,tp=profile[use].transpose(2,0,1).astype(np.int64)
    y=2*tp/(p+g[:,None])
    assert ((k>0)==(p>0)).all()
    parts,h=budget(p,tp,g,pi)
    grid_bound,grid_h=envelope(k,pi)
    # Marginal law over the same records, expressed as conditional-on-firing variance plus zeros.
    s=1-parts[:,0]
    mu=np.divide(parts[:,-1],s,out=np.zeros(len(s)),where=s>1e-14)
    gate=s*(1-s)*mu**2
    within=(((y-mu[:,None])**2)*(k>0))@pi
    np.testing.assert_allclose(gate+within,((y-parts[:,-1,None])**2)@pi,atol=1e-13)
    pair=pair_totals(y,k,a,b,w)
    assert np.all(pair.incompatible==pair.over4)
    pair["grid_pair_floor"]=pair.pop("pair_floor")
    pair["pair_floor"]=(.5*(p[:,b]-p[:,a])/np.maximum(1,p[:,b]+p[:,a])*(p[:,a]>0))@w
    assert np.all(pair.grid_pair_floor<=s-grid_bound+1e-12)
    assert np.all(pair.pair_floor<=parts[:,1]+1e-12)  # compare losses on the same lattice
    raw=z.index.to_frame(index=False)
    raw[PARTS]=parts
    raw["native_iou_bound"]=h
    raw["grid_iou_bound"]=grid_h
    raw["grid_dice_bound"]=grid_bound
    raw["gate_var"]=gate
    raw["within_var"]=within
    raw["weight"]=wt
    raw["first_possible_rank"]=np.where((k>0).any(1),2+(k>0).argmax(1),42)
    raw=pd.concat([raw,pair],axis=1)
    csvwrite(raw,"finite_image_draw")
    # Same conditional marginals, two INDEPENDENT halves (overlap allowed).
    # Pairwise differences calculated by sorting scores for the weighted Gini mean difference.
    ix=np.argsort(y,axis=1,kind="stable")
    sorted_y=np.take_along_axis(y,ix,axis=1)
    weight=pi[ix]*np.take_along_axis(k>0,ix,axis=1)
    indep_abs=2*np.sum(sorted_y*weight*(2*weight.cumsum(1)-weight-weight.sum(1,keepdims=True)),axis=1)
    np.testing.assert_allclose(weight.sum(1),s,atol=1e-14)
    assert np.all(indep_abs>=-1e-14)
    arms_b=B.loc[use]
    shared=((z.k>0)&(arms_b.k>0)).to_numpy()
    obs_abs=np.abs(z.dice.to_numpy()-arms_b.dice.to_numpy())
    obs_xor=((z.k>0)^(arms_b.k>0)).to_numpy()
    summaries=[]
    for scope,name,q in subgroups(z,True):
        v=wt[q]
        def av(u):
            return mean(np.asarray(u)[q],v)
        c=av(pair.both)
        record=dict(scope=scope,name=name,n=q.sum(),both_n=shared[q].sum(),one_n=obs_xor[q].sum(),
                    exp_both=100*c,exp_one=100*av(pair.one),
                    law_pp=100*av(pair.common_abs)/c,observed_pp=100*av(obs_abs*shared)/av(shared) if av(shared) else np.nan,
                    all_pp=100*av(pair.all_abs),obs_all_pp=100*av(obs_abs),
                    independent_pp=100*av(indep_abs)/av(s**2),
                    independent_both=100*av(s**2),independent_one=100*av(2*s*(1-s)),
                    share_common=100*av(pair.common_abs)/av(pair.all_abs) if av(pair.all_abs)>0 else np.nan,
                    share_common_ss=100*av(pair.common_ss)/av(pair.common_ss+pair.discord_ss)
                    if av(pair.common_ss+pair.discord_ss)>0 else np.nan,
                    ratio2=100*av(pair.over2)/c,ratio4=100*av(pair.over4)/c,
                    pair_floor=100*av(pair.pair_floor),change=100*(1-av(pair.fixed_k)/c),
                    loose_pp=100*av(pair.loose_minus_strict),gate=av(gate),within=av(within),
                    native_max=100*av(h),grid_max=100*av(grid_h),
                    native_min_fail=100*av(s-h),grid_min_fail=100*av(s-grid_h),
                    positive_floor=int((q&(parts[:,1]>1e-12)).sum()),fixed_impossible=int((q&(s-grid_h>1e-12)).sum()))
        record.update({key:100*av(parts[:,idx]) for idx,key in enumerate(PARTS)})
        summaries.append(record)
    tab=pd.DataFrame(summaries)
    csvwrite(tab,"finite_summary")
    mix=[]
    for cat in CATS:
        mask=z.index.get_level_values("cat")==cat
        mix.append({"cat":cat,**mixture(p[mask],pi,parts[mask])})
    csvwrite(pd.DataFrame(mix),"fixed_target")
    # Aggregate by assignment BEFORE computing spread of the aggregate.
    units=[]
    contributions=[]
    for (cat,draw),ii in z.groupby(level=["cat","draw"]).indices.items():
        dy=y[ii][:,b]-y[ii][:,a]
        agree=k[ii][:,a]>0
        delta=dy.mean(0)
        signed2=delta**2@w
        common=agree.mean(0)
        common_abs=(np.abs(dy)*agree).mean(0)
        assert (common>0).all()
        middle=(common_abs/common)@w
        units.append(dict(cat=cat,draw=draw,sd_pp=100*np.sqrt(signed2),
                          abs_macro_pp=100*np.abs(delta)@w,
                          equal_split_pp=100*middle,pooled_pp=100*(common_abs@w)/(common@w),
                          actual_pp=100*(arms_b.dice.to_numpy()[ii]-z.dice.to_numpy()[ii]).mean()))
        contributions.append(np.stack([common,common_abs,np.abs(dy).mean(0),delta]))
    csvwrite(pd.DataFrame(units),"unit_law")
    c,ca,ab,delta=np.mean(contributions,axis=0)
    csvwrite(pd.DataFrame(dict(i=a+2,j=b+2,prob=w,both=c,mass=ca,common_pp=100*ca/c,
         all_abs_pp=100*ab,loose_pp=100*delta)),"atoms")
    normals=(profile[~use,:,0]>0)
    csvwrite(pd.DataFrame({"cat":m[~use].index.get_level_values("cat"),
                          "prob":normals@pi,"xor":(normals[:,a]^normals[:,b])@w}).groupby("cat").mean().reset_index(),"normal_law")
    assert np.isclose((ca@w)/(c@w)*100,tab.law_pp.iat[0])
    print(tab.iloc[0].to_string())
    print("Fixed-size pooled upper",pd.DataFrame(mix).mean(numeric_only=True).to_dict())
    print("Aggregate swap SD under independent unit assignments",np.linalg.norm(pd.DataFrame(units).sd_pp)/80)


if __name__=="__main__":
    integrate()
