"""Recompute the frozen endpoint, its controls and sensitivity to the sampling unit."""
import numpy as np
import pandas as pd

from records import DATA, KEYS, arms, weights, csvwrite, subgroups, mean

CONTRASTS=("D-M T-M Dt-T Dt-M D-T Fprime-M union-M D-Fprime D-union B0-M "
           "BB-B0 AB-M BA-B0 D-remove_gain cut_ties-M C-M C_at_M-M M_at_C-C").split()


def transitions(a,b):
    z=a.dice-b.dice
    u=a.hit>b.hit
    v=a.hit<b.hit
    good=(a.iou1>=.5)&(a.hit>0)
    old=(b.iou1>=.5)&(b.hit>0)
    w=weights(b)
    up=[int(i,16)&~int(j,16) for i,j in zip(a.region_bits,b.region_bits)]
    dn=[int(j,16)&~int(i,16) for i,j in zip(a.region_bits,b.region_bits)]
    small=[int(t,16) for t in b.small_bits]
    count=lambda bits:sum(v.bit_count() for v in bits)
    assert count(up)-count(dn)==(a.covered-b.covered).sum()
    n_gain=set(a[u].index.droplevel("draw"))
    n_loss=set(a[v].index.droplevel("draw"))
    return dict(dice_pp=100*w@z,image_pp=100*z.mean(),abs_pp=100*w@abs(z),
               better=(z>0).sum(),worse=(z<0).sum(),tied=(z==0).sum(),
               new=u.sum(),lost=v.sum(),net=u.sum()-v.sum(),
               high_gain=(good&~old).sum(),high_loss=(old&~good).sum(),
               new_images=len(n_gain),lost_images=len(n_loss),dual_images=len(n_gain&n_loss),
               loss_ge50=(v&(b.dice>=.5)).sum(),macro_hit_pp=100*w@(a.hit-b.hit),
               region_gain=count(up),region_loss=count(dn),
               small_gain=count(i&j for i,j in zip(up,small)),
               small_loss=count(i&j for i,j in zip(dn,small)),
               iou_pp=100*w@(a.iou1-b.iou1),alt_iou_pp=100*w@(a.iou2-b.iou2),
               grid_tp=w@(a.tp1-b.tp1),native_tp=w@(a.tp-b.tp),
               native_fp=w@((a.marked-a.tp)-(b.marked-b.tp)),area_diff=(a.marked!=b.marked).sum())


def uncertainty(d):
    order=pd.read_csv(DATA/"bootstrap_order.csv")
    diffs=d.groupby(level=["cat","pos"]).mean().loc[pd.MultiIndex.from_frame(order)]
    assert len(diffs)==780 and diffs.index.is_unique
    csvwrite(diffs.reset_index(),"image_effects")
    bycat=diffs.groupby(level="cat").mean()
    rng=np.random.Generator(np.random.PCG64(20261228))
    boot=np.zeros((20000,len(diffs.columns)))
    catrows=[]
    extremes=[]
    for cat in bycat.index:
        a=diffs.loc[cat].to_numpy()
        n=len(a)
        obs=rng.multinomial(n,np.full(n,1/n),size=len(boot))@a/n
        boot+=obs/len(bycat)
        for j,key in enumerate(diffs.columns):
            lo,hi=np.quantile(obs[:,j],[.025,.975])
            catrows.append(dict(cat=cat,contrast=key,n=n,pp=a[:,j].mean(),lo=lo,hi=hi))
        # Deliberately discard the largest positive or negative effects within each class.
        for frac in (0,.01,.05):
            cut=int(np.ceil(frac*n))
            vals=np.sort(a,axis=0)
            for mask,t in (("drop_low",vals[cut:]),("drop_high",vals[:n-cut]),
                           ("symmetric",vals[cut:n-cut])):
                extremes.append(pd.DataFrame(dict(cat=cat,frac=frac,tail=mask,removed=n-len(t),
                    contrast=diffs.columns,pp=t.mean(0))))
    table=pd.concat(extremes)
    tab=table.groupby(["contrast","tail","frac"]).agg(n_removed=("removed","sum"),pp=("pp","mean")).reset_index()
    csvwrite(tab,"tail_deletion")
    csvwrite(pd.DataFrame(catrows),"category_intervals")
    # The maximum standardized displacement over 18 Dice contrasts and one hit endpoint.
    # A descriptive sensitivity analysis conditional on all labels, banks and categories.
    centre=bycat.mean()
    sd=boot.std(0,ddof=1)
    assert (sd>0).all()
    joint=np.quantile(np.max(abs((boot-centre.to_numpy())/sd),axis=1),.95)
    low,high=np.quantile(boot,[.025,.975],axis=0)
    drop=(bycat.sum()-bycat)/(len(bycat)-1)
    out=pd.DataFrame(dict(pp=centre,lo=low,hi=high,sd=sd,joint=joint,joint_lo=centre-joint*sd,
                   joint_hi=centre+joint*sd,category_min=drop.min(),category_max=drop.max(),
                   positive_categories=(bycat>0).sum(),positive_images=(diffs>0).sum(),
                   negative_images=(diffs<0).sum(),tie_images=(diffs==0).sum()))
    csvwrite(out.rename_axis("contrast").reset_index(),"intervals")
    print(out.loc[["D-M","T-M","D-remove_gain","BB-B0","contact"]].round(5).to_string())


def effect_breakdown(y):
    m,d,c,b,t=[y[k] for k in ["M","D","C","B0","T"]]
    w=weights(m)
    cond=dict(alarms=np.select([(m.k>0)&(c.k>0),m.k>0,c.k>0],["both","M_only","C_only"],"neither"),
              blocks=np.select([(m.k>0)&(b.k>0),m.k>0,b.k>0],["both","M_only","B_only"],"neither"),
              area=np.select([m.k==0,2*m.k<m.grid,m.k>2*m.grid],["silent","small","large"],"possible"),
              contact=np.select([d.hit>m.hit,d.hit<m.hit,d.hit==1],["new","lost","kept"],"neither"),
              tiny=np.where(m.tiny>0,"any","none"),fallback=np.where(d.fallback>0,"fallback","no"))
    rows=[]
    for kind,v in cond.items():
        for tag in np.unique(v):
            a=(v==tag)
            row=dict(axis=kind,name=tag,n=a.sum(),weight=w[a].sum(),T_lost=((t.hit<m.hit)&a).sum(),
                     T_region_loss=(m.covered[a]-t.covered[a]).sum(),D_new=((d.hit>m.hit)&a).sum(),
                     D_lost=((d.hit<m.hit)&a).sum(),fall=d.fallback[a].sum())
            for comp in ["D-M","T-M","C-M","M_at_C-C","C_at_M-M","B0-M"]:
                l,r=comp.split("-")
                row[comp]=100*w[a]@(y[l].dice[a]-y[r].dice[a])
            rows.append(row)
    csvwrite(pd.DataFrame(rows),"partitions")
    # A second factorial table: feed either branch's gate and size to either ranking.
    # Empty ranks produce zero. Split the two paths equally (order-averaged differences).
    cells=[m.dice,y["C_at_M"].dice,y["M_at_C"].dice,c.dice]
    sh=(cells[2]-cells[0]+cells[3]-cells[1])/2
    sr=(cells[1]-cells[0]+cells[3]-cells[2])/2
    np.testing.assert_allclose(sh+sr,c.dice-m.dice,atol=1e-14)
    rows=[]
    for tag in np.unique(cond["alarms"]):
        a=cond["alarms"]==tag
        rows.append(dict(group=tag,n=a.sum(),budget_pp=100*w[a]@sh[a],
                    rank_pp=100*w[a]@sr[a],total_pp=100*w[a]@(c.dice[a]-m.dice[a])))
    csvwrite(pd.DataFrame(rows),"resource_paths")
    sub=[]
    for scope,name,q in subgroups(m,True):
        g=w[q]
        sub.append(dict(scope=scope,name=name,n=q.sum(),alarms=(m.k[q]>0).sum(),
                        new=(d.hit[q]>m.hit[q]).sum(),lost=(d.hit[q]<m.hit[q]).sum(),
                        tight_loss=(t.hit[q]<m.hit[q]).sum(),
                        **{s:100*mean(y[l].dice[q]-y[r].dice[q],g)
                           for s in CONTRASTS for l,r in [s.split("-")]}))
    csvwrite(pd.DataFrame(sub),"subgroups")
    use=m.k>0
    assert d.ap[use].notna().all() and m.ap[use].notna().all()
    csvwrite(pd.DataFrame([dict(n=use.sum(),dice_pp=100*mean((d.dice-m.dice)[use],w[use]),
        ap_pp=100*mean((d.ap-m.ap)[use],w[use]),m_ap=100*mean(m.ap[use],w[use]),
        d_ap=100*mean(d.ap[use],w[use]),fallback=d.fallback.sum(),
        n_tight_fallback=t.tight_fallback[use].sum())]),"conditional")


def summarize():
    x=arms()
    case=x["M"]["gt"]>0
    y={k:s[case] for k,s in x.items()}
    w=weights(y["M"])
    arms_out=[]
    for name,s in y.items():
        t=x[name][~case]
        z=t[t.k>0]
        arms_out.append(dict(arm=name,dice_pp=100*w@s.dice,hit_pp=100*w@s.hit,
            hits=s.hit.sum(),high=((s.iou1>=.5)&(s.hit==1)).sum(),alarms=(s.k>0).sum(),
            regions=s.covered.sum(),small=s.tiny_covered.sum(),fallback=s.fallback.sum(),
            normal=len(t),normal_alarms=len(z),normal_images=len(z.index.droplevel("draw").unique()),
            normal_median=z.marked.median(),normal_p95=z.marked.quantile(.95)))
    csvwrite(pd.DataFrame(arms_out),"arms")
    rows=[]
    differences={}
    for s in CONTRASTS:
        l,r=s.split("-")
        rows.append(dict(contrast=s,**transitions(y[l],y[r])))
        differences[s]=100*(y[l].dice-y[r].dice)
    differences["contact"]=100*(y["D"].hit-y["M"].hit)
    csvwrite(pd.DataFrame(rows),"effects")
    uncertainty(pd.DataFrame(differences))
    effect_breakdown(y)
    traces=pd.read_csv(DATA/"online.csv")
    assert len(traces)==1202 and (traces.called==traces.alarm).all()
    traces["M"]=traces.encode_ms+traces.lookup_F_ms+traces.mask_M_ms
    traces["D"]=traces.M+traces.lookup_FA_ms+traces.move_ms
    traces["T"]=traces.M+traces.mask_T_extra_ms
    tabs=[]
    for name,f in [("all",traces),("alarmed",traces[traces.called>0])]:
        for col in ["M","D","T","lookup_FA_ms","move_ms"]:
            tabs.append(dict(group=name,arm=col,n=len(f),p50=f[col].median(),p95=f[col].quantile(.95)))
    csvwrite(pd.DataFrame(tabs),"timing")


if __name__=="__main__":
    summarize()
