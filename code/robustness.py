"""Conditional sampling sensitivity for the exploratory contrasts, with image clusters intact."""
import numpy as np
import pandas as pd
from records import DATA, OUT, KEYS, CATS, csvwrite, arms
from gates import design_weights


def image_means(frame):
    return frame.groupby(["cat","pos"]).mean(numeric_only=True)


def build():
    tab=lambda k:pd.read_csv(OUT/(k+".csv"))
    frames={}
    for scheme in ["integrated","observed"]:
        g=tab("gate_"+scheme)
        for key in ["total","common","common_signed","entry_signed","common_abs"]:
            frames[scheme+"_"+key]=image_means(g)[key]*100
    g=tab("crossed_cases")
    for key in ["row_pp","col_pp","row_cap","col_cap"]:
        frames[key]=image_means(g.assign(selected=g.both*g[key])).selected
    for name,cols in [("fixed_images","silence within_size between_size mismatch conflict residual dice"),
                      ("shared_truth","ideal_draw pooled sharp at_size consistent observed spatial_first spatial_last")]:
        f=tab(name).set_index(["cat","pos"])
        for col in cols.split():
            frames[col]=f[col]
    frame=pd.DataFrame(frames)
    assert len(frame)==780 and not frame.isna().any().any()
    return frame


def functional(t):
    out=t.copy()
    for z in ["observed","integrated"]:
        for suffix in ["common_signed","common_abs"]:
            out[z+"_"+suffix+"_given"]=100*t[z+"_"+suffix]/t[z+"_common"]
    for col in ["row_pp","col_pp","row_cap","col_cap"]:
        out[col]=100*t[col]/t.observed_common
    out["edge_ratio"]=t.row_pp/t.col_pp
    out["capacity_ratio"]=t.row_cap/t.col_cap
    out["residual_ratio"]=out.edge_ratio/out.capacity_ratio
    out["budget_variation"]=t.ideal_draw-t.pooled
    out["net_shortfall"]=t.mismatch+t.conflict+t.residual
    return out


def resample(frame):
    rng=np.random.Generator(np.random.PCG64(20261228))
    order=pd.read_csv(DATA/"bootstrap_order.csv")
    f=frame.loc[pd.MultiIndex.from_frame(order)]
    bycat=f.groupby(level="cat").mean()
    boot=[]
    for c in CATS:
        v=f.loc[c].to_numpy()
        n=len(v)
        boot.append(rng.multinomial(n,np.full(n,1/n),size=20000)@v/n)
    boot=np.stack(boot)
    rows=[]
    for domain,ids in [("all",slice(None)),("mvtec_ad",slice(4)),("visa",slice(4,8))]:
        a=bycat.iloc[ids]
        mid=functional(a.mean().to_frame().T).iloc[0]
        conf=functional(pd.DataFrame(boot[ids].mean(0),columns=a.columns))
        leave=functional((a.sum()-a)/(len(a)-1))
        for key,val in mid.items():
            rows.append(dict(domain=domain,measure=key,estimate=val,lo=conf[key].quantile(.025),
                             hi=conf[key].quantile(.975),delete_min=leave[key].min(),delete_max=leave[key].max()))
    z=pd.DataFrame(rows)
    csvwrite(z,"conditional_ranges")
    print(z[z.measure.isin(["integrated_total","integrated_common_signed_given","edge_ratio",
                             "spatial_first","within_size"])].round(3).to_string(index=False))
    # Across-category aggregation under every nonempty category subset.
    selection=[]
    for mask in range(1,2**len(CATS)):
        cats=[c for i,c in enumerate(CATS) if mask&(1<<i)]
        a=functional(bycat.loc[cats].mean().to_frame().T).iloc[0]
        selection.append(dict(n_cat=len(cats),selected="|".join(cats),net=a.integrated_total,
                              common=a.integrated_common_signed_given,ratio=a.edge_ratio,
                              spread=a.within_size,spatial=a.conflict+a.residual))
    csvwrite(pd.DataFrame(selection),"subsets")


def network_free_totals():
    s=arms()["M"]
    keep=s["gt"]>0
    prof=np.load(DATA/"levels.npz",allow_pickle=False)["counts"]
    p=prof[keep,:,1]
    t=prof[keep,:,2]
    y=s[keep]
    g=y["gt"].to_numpy()[:,None]
    w=design_weights()[1][0]
    v=np.minimum(p,g)
    tags=np.select([p==0,2*p<g,p>2*g],["silent","small","large"],"possible")
    f=pd.DataFrame(index=y.index)
    for z in ["silent","small","large","possible"]:
        mask=tags==z
        f[z+"_rate"]=100*(mask@w)
        f[z+"_location"]=100*((2*(v-t)/(p+g)*mask)@w)
        f[z+"_cap"]=100*((2*v/(p+g)*mask)@w)
    f["positive"]=100*((p>0)@w)
    f["contact"]=100*((t>0)@w)
    f["relative"]=100*(np.divide(t,v,where=v>0,out=np.zeros_like(p,dtype=float))@w)
    f["oversize_fp"]=(np.maximum(p-g,0)@w)
    f["known_area"]=100*((2*v/(p+g))@w)
    f["attained"]=100*((2*t/(p+g))@w)
    f["unit"]=100*((p>g)@w)
    cat=f.groupby(level="cat").mean()
    cat.loc["all"]=cat.mean()
    cat["conditional_relative"]=100*cat.relative/cat.positive
    cat["relative_means"]=100*cat.attained/cat.known_area
    csvwrite(cat.reset_index(),"normalization")
    # Orient the pair by strictness and show the effect on normal images separately.
    q=prof[~keep,:,0]>0
    meta=pd.read_csv(DATA/"thresholds.csv.gz").set_index(["cat","draw"]).loc[s[~keep].index.droplevel("pos")]
    j=np.sort(meta[["rank_A","rank_B"]].to_numpy(),axis=1)-2
    f=pd.DataFrame(index=s[~keep].index)
    f["strict"]=100*q[np.arange(len(j)),j[:,0]]
    f["loose"]=100*q[np.arange(len(j)),j[:,1]]
    ranks=pd.read_csv(OUT/"rank_pairs.csv")
    f["strict_law"]=100*q[:,ranks.i.to_numpy()-2]@ranks.prob.to_numpy()
    f["loose_law"]=100*q[:,ranks.j.to_numpy()-2]@ranks.prob.to_numpy()
    cat=f.groupby(level="cat").mean()
    cat.loc["macro"]=cat.mean()
    cat.loc["pooled"]=f.mean()
    csvwrite(cat.reset_index(),"normal_alarm")


if __name__=="__main__":
    resample(build())
    network_free_totals()
