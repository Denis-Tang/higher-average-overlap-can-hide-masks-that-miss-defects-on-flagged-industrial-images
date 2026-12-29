"""What limits can be stated from saved mask areas without a test-image label?"""
import numpy as np
import pandas as pd
from identities import envelope
from records import ROOT, DATA, OUT, csvwrite


def ceilings(area, weights):
    """Each entry is a (normal allocation, threshold rank) x native mask size panel."""
    n, draws, levels = area.shape
    assert len(weights)==levels and np.isclose(weights.sum(),1)
    positive = ((area > 0) @ weights).mean(axis=1)
    per_chain = envelope(area.reshape(n*draws,levels), weights)[0].reshape(n,draws).mean(axis=1)
    q = np.tile(weights, draws) / draws
    # All maximizers can be searched among the distinct positive predicted sizes.
    joint = []
    for p in area.reshape(n,-1):
        g = np.unique(p[p>0])[:,None]
        joint.append(float(np.max((2*np.minimum(g,p)/(g+p))@q,initial=0)))
    return np.column_stack([positive,per_chain,joint])


def top_means(scores):
    a = np.sort(scores, axis=0)[::-1]
    return a.cumsum(axis=0)/np.arange(1,len(a)+1)[:,None]


def hidden_membership(stats):
    # An earlier suite supplies only aggregate sizes. Do not read membership or test masks.
    counts = pd.read_csv(ROOT/"archive/data/allocation.csv",usecols=["cat","n_good","n_bad"])
    counts = counts.drop_duplicates().set_index("cat")
    assert counts.index.is_unique
    assert (stats.groupby("cat").size()==counts.sum(axis=1).sort_index()).all()
    names=["alarm","chain","size"]
    data=stats[names].to_numpy()
    curve=pd.DataFrame(top_means(data),columns=names)
    curve.insert(0,"count",np.arange(1,len(curve)+1))
    assert (np.diff(curve[names],axis=0)<1e-12).all()
    csvwrite(curve,"hidden_curve")
    rows=[]
    for cat,t in stats.groupby("cat"):
        k=int(counts.loc[cat,"n_bad"])
        row=dict(cat=cat,count=k,n=len(t))
        row.update(zip(names,top_means(t[names].to_numpy())[k-1]))
        rows.append(row)
    category=pd.DataFrame(rows)
    csvwrite(category,"hidden_categories")
    macro=category[names].mean().to_numpy()
    K=int(category["count"].sum())
    pooled=curve.loc[K-1,names].to_numpy()
    result=pd.DataFrame(dict(bound=names,macro=macro,pooled=pooled,
                            max_count_2_of_3=(curve[names]>=2/3).sum().to_numpy()))
    csvwrite(result,"hidden_limits")
    print(result.to_string(index=False))
    return category


def main():
    # This first stage neither selects defective images nor uses defect-mask area.
    keys = pd.read_csv(DATA/"development.csv.gz",usecols=["cat","pos","draw","arm"])
    keys = keys.loc[keys.arm=="M"].sort_values(["cat","draw","pos"]).drop(columns="arm")
    perm = keys.reset_index(drop=True).sort_values(["cat","pos","draw"]).index
    ids = keys[["cat","pos"]].drop_duplicates().sort_values(["cat","pos"]).reset_index(drop=True)
    assert len(ids)==1202 and len(keys)==12020 and not keys.duplicated().any()
    assert np.array_equal(keys.draw.to_numpy()[perm],np.tile(np.arange(10),len(ids)))
    raw = np.load(DATA/"levels.npz",allow_pickle=False)["counts"][:, :, 1]
    area = raw[perm].reshape(len(ids),10,40)
    w = pd.read_csv(OUT/"rank_marginal.csv").prob.to_numpy()
    w = w / w.sum()
    values = ceilings(area,w)
    assert np.max(np.diff(values,axis=1))<1e-10
    stats = ids.copy()
    stats[["alarm","chain","size"]] = values
    csvwrite(stats,"area_limits")

    category = hidden_membership(stats)

    # Audit against the image list and comparisons that require labels.
    truth = pd.read_csv(OUT/"shared_truth.csv").set_index(["cat","pos"])
    active = pd.MultiIndex.from_frame(ids).isin(truth.index)
    assert np.array_equal(ids.loc[active].to_numpy(),truth.reset_index()[["cat","pos"]].to_numpy())
    np.testing.assert_allclose(values[active,1:]*100,truth[["ideal_draw","pooled"]],atol=1e-8)
    assert truth.groupby("cat").size().equals(category.set_index("cat")["count"])
    assert (truth.groupby("cat")["observed"].mean()/100 <= category.set_index("cat")["size"]+1e-10).all()
    labeled = np.column_stack([values[active],truth[["sharp","at_size","consistent","observed"]].to_numpy()/100])
    rows=[]
    for tag,t in [("1/2",1/2),("2/3",2/3),("4/5",4/5)]:
        margin=float(np.min(np.abs(np.r_[values.ravel(),labeled.ravel()]-t)))
        assert margin>1e-8
        for j,key in enumerate(["alarm","chain","size","sharp","at_size","consistent","observed"]):
            bad = labeled[:,j]<t
            assert not (bad & (labeled[:,-1]>=t)).any()
            hit = int(bad.sum())
            row=dict(target=tag,measure=key,below=hit,margin=margin)
            if j<3:
                n_rejected=int((values[:,j]<t).sum())
                lower=max(0,n_rejected-int((~active).sum()))
                upper=min(int(active.sum()),n_rejected)
                assert lower<=hit<=upper
                row.update(mixed_below=n_rejected,at_least=lower,at_most=upper,
                           normal_below=n_rejected-hit)
            rows.append(row)
    table=pd.DataFrame(rows)
    csvwrite(table,"limit_counts")
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
