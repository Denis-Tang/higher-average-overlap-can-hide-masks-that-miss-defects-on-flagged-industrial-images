"""Orient the two cutoffs and separate changes among joint alarms from entry."""
from math import comb
import numpy as np
import pandas as pd
from records import DATA,OUT,CATS,arms,csvwrite,subgroups,weights,mean
from identities import budget,paired_ranks


def marginal(N,n,r):
    """Rank probabilities of a random n-subset of a finite pool of N, in all N positions."""
    prob=np.array([comb(i-1,r-1)*comb(N-i,n-r)/comb(N,n) for i in range(1,N+1)])
    assert np.isclose(prob.sum(),1)
    return prob


def design_weights():
    rankings=[("original",marginal(78,39,2)),("third_of_59",marginal(78,59,3))]
    for rank in range(1,79):
        rankings.append((f"omit_{rank}",np.insert(marginal(77,39,2),rank-1,0.)))
    W=[]
    for name,vec in rankings:
        assert np.isclose(vec.sum(),1) and not vec[0] and not vec[41:].any()
        W.append(vec[1:41])
    assert np.allclose(np.mean(W[2:],axis=0),W[0])
    return [v[0] for v in rankings],np.stack(W)


def lever(p,t,g,norm,m):
    names,W=design_weights()
    out=[]
    for name,w in zip(names,W):
        parts,_=budget(p,t,g,w)
        cats=pd.DataFrame(parts,index=m.index,columns=["silent","spread","size","space","dice"]).groupby(level="cat").mean()
        cats.loc["all"]=cats.mean()
        for cat,v in cats.iterrows():
            out.append(dict(scenario=name,cat=cat,**(v*100).to_dict(),
                  normal_pooled=100*norm@w if cat=="all" else np.nan))
    csvwrite(pd.DataFrame(out),"influence")


def gates():
    x=arms()
    a=x["M"]
    b=x["B0"]
    defect=(a["gt"]>0).to_numpy()
    m=a[defect]
    wt=weights(m).to_numpy()
    t=pd.read_csv(DATA/"thresholds.csv.gz").set_index(["cat","draw"])
    A=t.loc[m.index.droplevel("pos"),"rank_A"].to_numpy()-2
    B=t.loc[m.index.droplevel("pos"),"rank_B"].to_numpy()-2
    ij=np.array(list(paired_ranks())).T-2
    prob=np.array([c/comb(78,39) for c in paired_ranks().values()])
    counts=np.load(DATA/"levels.npz",allow_pickle=False)["counts"]
    k,p,tp=counts[defect].transpose(2,0,1)
    g=m["gt"].to_numpy()
    y=2*tp/(p+g[:,None])
    normal=(counts[~defect,:,0]>0).mean(0)
    rows=[]
    for scheme in ("observed","integrated","i2","i3","top6","tail10"):
        if scheme=="observed":
            i=np.minimum(A,B)
            j=np.maximum(A,B)
            assert np.all(i<j)
            r=np.arange(len(m))
            pos=(r[:,None],i[:,None])
            neg=(r[:,None],j[:,None])
            w=np.ones(1)
        else:
            select=dict(integrated=prob>0,i2=ij[0]==0,i3=ij[0]==1,top6=ij[1]<=4,tail10=ij[1]>8)[scheme]
            pos,neg=(slice(None),ij[0,select]),(slice(None),ij[1,select])
            w=prob[select]
            w/=w.sum()
        strict=y[pos]
        loose=y[neg]
        joined=k[pos]>0
        new=(~joined)&(k[neg]>0)
        d=loose-strict
        assert (d[~joined]>=0).all()
        tab=m.index.to_frame(index=False)
        tab["weight"]=wt
        for nm,arr in dict(common=joined,entry=new,common_gain=joined&(d>0),common_loss=joined&(d<0),
                    common_abs=joined*abs(d),common_signed=joined*d,entry_signed=new*d,total=d,
                    strict_score=strict,loose_score=loose,retained_touch=((tp[pos]>0)&(tp[neg]>0)),
                    extra_touch=((tp[pos]==0)&(tp[neg]>0)),common_touch=joined&((tp[pos]==0)&(tp[neg]>0)),
                    entry_touch=new&(tp[neg]>0)).items():
            tab[nm]=arr@w
        np.testing.assert_allclose(tab.common_signed+tab.entry_signed,tab.total,atol=1e-13)
        if scheme in ("observed","integrated"):
            csvwrite(tab,"gate_"+scheme)
        for scope,name,q in subgroups(m,scheme in ("observed","integrated")):
            v={key:100*mean(tab.loc[q,key],wt[q]) for key in tab.columns[4:]}
            v["signed_pp"]=100*v["common_signed"]/v["common"] if v["common"] else np.nan
            v["abs_pp"]=100*v["common_abs"]/v["common"] if v["common"] else np.nan
            v["normal_pooled"]=100*(normal[neg[1]]@w-normal[pos[1]]@w) if scope=="all" and scheme!="observed" else np.nan
            rows.append(dict(scope=scope,name=name,scheme=scheme,**v))
    tab=pd.DataFrame(rows)
    csvwrite(tab,"gate_summary")
    print(tab.loc[tab.scope=="all",["scheme","common","entry","common_signed","entry_signed","total","signed_pp","abs_pp","normal_pooled"]].round(4).to_string(index=False),flush=True)
    lever(p,tp,g,normal,m)


if __name__=="__main__":
    gates()
