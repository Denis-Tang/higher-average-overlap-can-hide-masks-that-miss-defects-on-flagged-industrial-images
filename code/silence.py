"""Recipient maps under donor sizes. G4 admission is never updated with L4 results."""
import numpy as np
import pandas as pd
from records import DATA,KEYS,arms,csvwrite


def groupings(t):
    yield "all","all",np.ones(len(t),bool)
    yield "omission","no_screw",t.cat!="mvtec_ad/screw"
    for c in sorted(t.cat.unique()):
        yield "cat",c,t.cat==c


def a100(x):
    z=pd.read_csv(DATA/"silent.csv.gz")
    assert len(z)==833 and not z.duplicated(KEYS).any()
    j=pd.MultiIndex.from_frame(z[KEYS])
    m,c=x["M"].loc[j],x["C"].loc[j]
    assert ((m.k>0)^(c.k>0)).all() and ((z.donor=="M").to_numpy()==(m.k>0).to_numpy()).all()
    assert (m["gt"]>0).all()
    assert (z.k.to_numpy()==(m.k+c.k).to_numpy()).all()
    z["donor_dice"]=(m.dice+c.dice).to_numpy()
    z["donor_hit"]=(m.hit+c.hit).to_numpy()
    z["donor_high"]=(((m.iou1>=.5)&(m.hit>0))|((c.iou1>=.5)&(c.hit>0))).to_numpy()
    z["feasible"]=(2*z.k>=m.grid.to_numpy()) & (2*m.grid.to_numpy()>=z.k)
    assert not ((z.donor_high | z.high.astype(bool)) & ~z.feasible).any()
    z["id"]=z["cat"]+"/"+z["pos"].astype(str)
    z["advantage"]=z.dice-z.other_mean
    z["size_gain"]=z.dice-z.matched_mean
    z["beats_all"]=z.dice>z.other_max+1e-14
    z["private_high"]=(z.high>0)&(z.any_high==0)
    z["worst_high"]=z.high*(1-z.fallback)
    z["worst_dice"]=z.dice*(1-z.fallback)
    stat=[]
    for scope,name,sel in groupings(z):
        for donor in ["either","M","C"]:
            for tied in ["all","unambiguous"]:
                v=z[sel&((z.donor==donor)|(donor=="either"))&((z.fallback==0)|(tied=="all"))]
                if not len(v):
                    continue
                f=v.groupby("id").mean(numeric_only=True)
                u=v[v.matched_n>0]
                stat.append(dict(scope=scope,name=name,donor=donor,ties=tied,n=len(v),
                     images=len(f),fallback=v.fallback.sum(),contact=v.hit.sum(),high=v.high.sum(),
                     other_high=v.any_high.sum(),only_own=v.private_high.sum(),better_all=v.beats_all.sum(),
                     pairs=v.other_n.sum(),matched=len(u),matched_pairs=v.matched_n.sum(),
                     matched_own_pp=100*u.dice.mean(),matched_other_pp=100*u.matched_mean.mean(),
                     conditional_pp=100*v.dice.mean(),wrong_pp=100*v.other_mean.mean(),
                     donor_pp=100*v.donor_dice.mean(),donor_hit=v.donor_hit.sum(),
                     no_donor_touch=(v.donor_hit==0).sum(),hit_without_touch=v.hit[v.donor_hit==0].sum(),
                     conservative=v.worst_high.sum(),conservative_pp=100*v.worst_dice.mean(),
                     macro_image_pp=100*f.dice.mean(),image_wrong_pp=100*f.other_mean.mean(),
                     image_high=100*f.high.mean(),image_adv=100*f.advantage.mean(),
                     image_above=(f.advantage>0).sum(),image_below=(f.advantage<0).sum()))
    tab=pd.DataFrame(stat)
    csvwrite(tab,"silent")
    print(tab.loc[(tab.scope=="all")&(tab.donor=="either")].T.to_string())
    # The wrong-mask contrast alone cannot establish information beyond the emitting bank.
    u=z[z.fallback==0]
    pairs=[]
    for scope,name,keep in groupings(u):
        v=u[keep]
        for group,mask in [("all",v.k>0),("no_touch",v.donor_hit==0),("touch",v.donor_hit>0),
                        ("high",v.donor_high),("not_high",~v.donor_high),("feasible",v.feasible)]:
            a=v[mask]
            if a.empty:
                continue
            f=a.groupby("id").mean(numeric_only=True)
            both=(a.high.astype(bool) & a.donor_high).sum()
            pairs.append(dict(scope=scope,name=name,group=group,n=len(a),images=len(f),eligible=a.feasible.sum(),
                donor_high=a.donor_high.sum(),recipient_high=a.high.sum(),both=both,
                gained=a.high.sum()-both,lost=a.donor_high.sum()-both,
                donor_hit=int(a.donor_hit.sum()),recipient_hit=a.hit.sum(),contact_both=int((a.hit*a.donor_hit).sum()),
                own=100*a.dice.mean(),donor=100*a.donor_dice.mean(),other=100*a.other_mean.mean(),
                matched=100*a.matched_mean.mean(),image_difference=100*(f.dice-f.donor_dice).mean()))
    v=pd.DataFrame(pairs)
    csvwrite(v,"donor_control")
    print(v[v.scope=="all"].round(4).to_string(index=False))


def l4():
    official=pd.read_csv(DATA/"g4_scope.csv")
    assert len(official)==234 and official.high_min.sum()==11 and official.high_max.sum()==231
    scope=official.groupby("stage").agg(n=("stage","size"),old_blank=("old_blank","sum"),
                                        low=("high_min","sum"),up=("high_max","sum"))
    csvwrite(scope.join(pd.crosstab(official.stage,official.loss)).reset_index(),"g4_scope")
    o=pd.read_csv(DATA/"l4_observations.csv")
    keys=["cat","bb","draw","bank","position"]
    base=official[official.stage=="A"].set_index(keys).sort_index()
    copy=o.set_index(keys).sort_index()
    assert base.index.equals(copy.index) and base.index.is_unique
    for name in ["loss","k","old_blank","m_tp","duplicate","g"]:
        assert (base[name]==copy[name]).all()
    controls=pd.read_csv(DATA/"l4_wrong.csv")
    bounds=pd.read_csv(DATA/"l4_threshold.csv")
    banks=pd.read_csv(DATA/"l4_banks.csv")
    assert len(o)==149 and len(banks)==54 and not banks.official_admitted.any() and not banks.g4_exact.any()
    assert o.old_blank.all() and not o.official_admitted.any() and (o.high_min==o.high_max).all()
    assert (o.alt_min==o.alt_max).all()
    assert len(controls)==144 and len(bounds)==162
    t=o.merge(controls,how="left",on=["key","position"],validate="many_to_one")
    assert (t.true==t.high_min).all()
    rows=[]
    for tag,s in [("all",t),("unique",t[t.duplicate==0])]:
        for scope,name,q in groupings(s):
            f=s[q]
            hits=f.groupby(["cat","position"]).high_min.mean()
            rows.append(dict(set=tag,scope=scope,name=name,n=len(f),images=len(hits),contact=f.contact_min.sum(),
                high=f.high_min.sum(),alternate=f.alt_min.sum(),both=(f.alt_min*f.high_min).sum(),
                image_high=100*hits.mean(),wrong_pairs=f.pairs.sum(),any_wrong=f.any_wrong.sum(),
                exclusive=f.only_true.sum(),official=f.official_admitted.sum()))
    tab=pd.DataFrame(rows)
    csvwrite(tab,"sensitivity_l4")
    csvwrite(bounds.groupby("max_alarms")[["oracle","rank"]].sum().reset_index(),"threshold_l4")
    print(tab[tab.scope=="all"].round(3).to_string(index=False))


if __name__=="__main__":
    a100(arms())
    l4()
