"""From de-identified membership frequencies to fixed-target Dice bounds."""
import numpy as np
import pandas as pd

from identities import envelope, budget
from records import DATA, OUT, CATS, KEYS, arms, csvwrite, weights

GEOM=["silence","within_size","between_size","mismatch","conflict","residual","dice"]


def utility(rank,count,p,g,w):
    """Expected F-measure at optimal target cardinality g, with one-sided slopes.

    First appearance within each chain has sentinel 40 when absent.
    A pattern stands for count identical native pixels. Unseen pixels have
    zero utility and may fill remaining slots for a known target size.
    """
    if not len(count):
        return 0.,0.,0.
    rev=np.cumsum((2*w/(p+g))[:,::-1],axis=1)[:,::-1]
    scores=np.pad(rev,((0,0),(0,1)))[np.arange(len(p)),rank].mean(1)
    o=np.argsort(-scores)
    n=count[o].astype("int64")
    cum=np.cumsum(n)
    take=np.clip(g-(cum-n),0,n)
    left=cum.searchsorted(g,side="left")
    right=cum.searchsorted(g,side="right")
    return (float(np.sum(take*scores[o],dtype=np.float64)),scores[o[left]] if left<len(o) else 0.,
            scores[o[right]] if right<len(o) else 0.)


def equality(rank,count,p,w,h,N):
    """Can one h-pixel mask saturate the size ceiling at all positive-weight levels?"""
    assert 1<=h<=N
    levels=np.arange(len(w))
    below=np.where((p<=h)&(w>0),levels,-1).max(axis=1)
    above=np.where((p>=h)&(w>0),levels,len(w)).min(axis=1)
    required=(rank<=below).any(axis=1)
    allowed=((rank<=above)|(above==len(w))).all(axis=1)
    l=int(count[required].sum())
    u=int(count[allowed].sum()) if (above<len(w)).any() else N
    breach=int(count[required&~allowed].sum())
    return dict(lower=l,upper=u,outside=breach,compatible=(l<=h<=u and breach==0))


def optimize(rank,count,p,w,tol=1e-10):
    """Maximize over one *unknown* native label shared by every draw.

    Interpolate cells' convex reciprocal weights between l and r. The sum
    of the top h weights for fixed endpoint denominators is concave in h.
    Its tangent at l (right slope) or r (left slope) gives a quadratic
    upper bound throughout the interval. See SI. Deterministic pruning.
    """
    top=int(np.sum(count))
    if top==0:
        return 0.,1,0,0.
    memo={}
    def value(h):
        if h not in memo:
            memo[h]=utility(rank,count,p,h,w)
        return memo[h]
    def bound(l,r):
        fl,_,a=value(l)
        fr,b,_=value(r)
        k=max(0.,(a-b)*(r-l))
        x=np.clip(.5+(fr-fl)/(2*k),0.,1.) if k else float(fr>fl)
        return fl*(1-x)+fr*x+x*(1-x)*k
    # Geometric spacing initializes the search without looking at any label.
    points=sorted(set([1,top]+[2**j for j in range(top.bit_length())]))
    best,pos=max((value(i)[0],i) for i in points)
    stack=sorted((bound(l,r),l,r) for l,r in zip(points,points[1:]) if r-l>1)
    ceiling=best
    while stack:
        cap,l,r=stack.pop()
        # Leave some margin for ordinary floating-point evaluation. The
        # reported numerical tolerance is not a rigorous interval guarantee.
        if cap+min(tol/10,1e-12)<=best+tol:
            ceiling=max(ceiling,cap)
            continue
        mid=(l+r)//2
        f=value(mid)[0]
        assert f<=cap+1e-11
        if f>best:
            best,pos=f,mid
        stack.extend(sorted((bound(i,j),i,j) for i,j in [(l,mid),(mid,r)] if j-i>1))
    return best,pos,len(memo),max(0.,ceiling-best)


def optimal_tie(df,g,sign):
    """Dinkelbach iteration for native Dice at a fixed number of tied grid cells.

    Upper/lower bounds over all plateau subsets, including those that split a component.
    The operational rule falls back. A relaxed completion is not a proposed readout.
    """
    k,p,t=df[["need","forced_p","forced_t"]].iloc[0]
    a,b,c=df[["a","t","n"]].to_numpy().T
    prev=0.
    for _ in range(100):
        order=np.argsort(-sign*(2*b-prev*a))
        how=np.clip(k-(np.cumsum(c[order])-c[order]),0,c[order])
        assert how.sum()==k
        val=2*(t+how@b[order])/(p+g+how@a[order])
        if val==prev:
            return val
        prev=val
    raise ArithmeticError("fractional optimization did not converge")


def tie_table(x):
    m=x["M"]
    donor=m[m["gt"]>0]
    w=weights(donor)
    result=[]
    tab=pd.read_csv(DATA/"tie_counts.csv")
    for key,v in tab.groupby(KEYS):
        g=donor.loc[key,"gt"]
        low,up=[optimal_tie(v,g,j) for j in (-1,1)]
        ref=donor.loc[key,"dice"]
        cut=x["cut_ties"].loc[key,"dice"]
        assert x["D"].loc[key,"fallback"] and low-1e-12<=cut<=up+1e-12
        result.append(dict(zip(KEYS,key),lower=low,upper=up,ref=ref,cut=cut,weight=w.loc[key]))
    assert len(result)==x["D"].loc[donor.index,"fallback"].sum()
    df=pd.DataFrame(result)
    csvwrite(df,"plateau_bounds")
    original=x["D"].loc[donor.index,"dice"]-donor.dice
    vals={k:100*(w@original+df.weight@(df[k]-df.ref)) for k in ["lower","ref","cut","upper"]}
    csvwrite(pd.DataFrame([vals]),"plateau_summary")
    print("Fallback sensitivity (pp)",vals)


def compute():
    x=arms()
    tie_table(x)
    m=x["M"]
    labels=m[m["gt"]>0]
    counts=np.load(DATA/"levels.npz",allow_pickle=False)["counts"][m["gt"]>0]
    law=pd.read_csv(OUT/"rank_marginal.csv")
    w=law.prob.to_numpy()
    w=w/w.sum()
    t=np.load(DATA/"patterns.npz",allow_pickle=False)
    key,ptr,rank,num=(t[i] for i in ("key","ptr","rank","n"))
    index=0
    out=[]
    detailed=[]
    check=[]
    ex=pd.read_csv(OUT/"agreement.csv").query("illustration == 1").iloc[0]
    for (cat,pos),ii in labels.groupby(level=["cat","pos"]).indices.items():
        assert np.array_equal(key[index],[CATS.index(cat),pos])
        assert np.array_equal(labels.iloc[ii].index.get_level_values("draw"),np.arange(10))
        g=int(labels.iloc[ii]["gt"].iat[0])
        p=counts[ii,:,1]
        y=counts[ii,:,2]
        sl=slice(ptr[index],ptr[index+1])
        pattern,mass=rank[sl],num[sl]
        for j in range(10):
            area=np.bincount(pattern[:,j],weights=mass,minlength=41).cumsum()[:40]
            assert np.array_equal(area,p[j])
        pooled,_=envelope(p.reshape(1,-1),np.tile(w,10)/10)
        part,_=budget(p,y,np.full(10,g),w)
        silence,spread,size,space,dice=part.mean(0)
        best=pooled[0]
        target=utility(pattern,mass,p,g,w)[0]
        sharp,pos_best,n_eval,gap=optimize(pattern,mass,p,w)
        assert best+1e-10>=sharp>=target-1.1e-10 and gap<=1.1e-10
        precise,_,fine_calls,_=optimize(pattern,mass,p,w,tol=1e-13)
        assert abs(precise-sharp)<1.1e-10
        eq=equality(pattern,mass,p,w,g,int(labels.iloc[ii].pixels.iat[0]))
        if eq["compatible"]:
            assert abs(space+dice-target)<1e-11
            target=space+dice  # exact equality from inclusion, suppress signed roundoff
        check.append(dict(cat=cat,pos=pos,**eq,coarse_calls=n_eval,fine_calls=fine_calls,
                          abs_change=abs(precise-sharp),union=mass.sum(),g=g))
        detailed.append(dict(cat=cat,pos=pos,known_area=g,optimizer=pos_best,calls=n_eval,gap=gap,
            ideal_draw=100*(1-silence-spread),pooled=100*best,sharp=100*sharp,
            at_size=100*(space+dice),consistent=100*target,observed=100*dice,
            spatial_first=100*(best-sharp),area_last=100*(sharp-target),
            area_first=100*(best-space-dice),spatial_last=100*(space+dice-target)))
        vals=np.array([silence,spread,1-silence-spread-best,best-(space+dice),
                       space+dice-target,target-dice,dice])
        assert np.all(vals>-1e-11) and np.isclose(vals.sum(),1)
        out.append(dict(cat=cat,pos=pos,g=g,**dict(zip(GEOM,100*vals))))
        if cat==ex["cat"] and pos==ex.pos:
            j=int(ex.draw)
            pv=p[j]
            # Include every vertex and the actual g when drawing this one-dimensional bound.
            h=max(g,max(pv))
            sizes=np.unique(np.r_[pv[pv>0],g,np.geomspace(max(1,min(g,min(pv[pv>0]))//4),h*3,650).astype(int)])
            f=lambda z:(2*np.minimum(z[:,None],pv)/(z[:,None]+pv))@w
            C=f(sizes)
            opt=1-part[j,0]-part[j,1]
            assert np.isclose(max(C),opt)
            csvwrite(pd.DataFrame(dict(g=sizes,cap_pp=100*C,actual=sizes==g,
                                       optimum=sizes==sizes[C.argmax()],observed_pp=100*part[j,-1])),"example_curve")
            csvwrite(pd.DataFrame(dict(rank=np.arange(2,42),p=pv,prob=w)),"example_areas")
        index+=1
        if index%100==0:
            print("Completed",index,"of 780",flush=True)
    csvwrite(pd.DataFrame(check),"numerical_check")
    byimage=pd.DataFrame(detailed)
    csvwrite(byimage,"shared_truth")
    group=byimage.groupby("cat")[list(byimage.columns[6:])].mean()
    group.loc["all"]=group.mean()
    csvwrite(group.reset_index(),"shared_bounds")
    print(group.iloc[-1].round(5).to_dict())
    tab=pd.DataFrame(out)
    csvwrite(tab,"fixed_images")
    cat=tab.groupby("cat")[GEOM].mean()
    cat.loc["all"]=cat.mean()
    csvwrite(cat.reset_index(),"fixed_partition")
    print(cat.round(4).to_string())


if __name__=="__main__":
    compute()
