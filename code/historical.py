"""Checks and contrasts across the original archive, P1--P6 and the six audit dispositions."""
import numpy as np
import pandas as pd
from records import ROOT,OLD,DATA,CATS,csvwrite

def read(name):
    return pd.read_csv(ROOT/"archive/data"/(name+".csv"))


def original():
    perm=pd.read_csv(DATA/"permutation.csv")
    assert len(perm)==36 and (perm.n>0).sum()==35
    assert perm.loc[perm.n==0,["rule","group"]].values.tolist()==[["conformal_normal_fpa_001","mvtec_ad__finite_only"]]
    assert perm.loc[perm.n>0].eval("null <= nominal").all()
    small=pd.read_csv(DATA/"small_categories.csv")
    assert len(small)==8 and sum(small.cat.isin(CATS))==4
    s=read("shift")
    s=s[s.cat.str.startswith("mvtec_ad/")]
    assert (s.sufficient.eq(1)==(s.n_comm>=np.ceil(1/s.alpha)-1)).all()
    rows=[]
    for key,group in s.groupby(["alpha","policy"]):
        for label,frame in [("all",group),("finite_comm",group[group.sufficient==1])]:
            rows.append(dict(alpha=key[0],policy=key[1],scope=label,categories=len(frame),
                             far=frame.far.mean(),disabled=frame.off.mean()))
    csvwrite(pd.DataFrame(rows),"drift")
    cases=read("nested")
    assert len(cases)==2133
    effects=[]
    for (src,b,m),rows in cases.groupby(["source","bb","model"]):
        z=rows.copy()
        den=lambda r:z.G+z[r+"_fp_good"]+z[r+"_fp_bad"]
        z["iou"]=100*(z.cc_tp/den("cc")-z.max_tp/den("max"))
        z["hit"]=100*z.new_hits/z.n_bad
        z["normal"]=100*(z.cc_calls-z.max_calls)/z.n_good
        z["half"]=100*(z.cc_majority-z.max_majority)/z.n_bad
        z["same_nb"]=z.cc_calls==z.max_calls
        z["same"]=z.same_nb&(z.max_empty==z.cc_empty)
        z["opposite"]=(z.iou<0)&(z.hit>0)
        z["conflict"]=(z.iou<0)&(z.half>0)
        z["equal_mass"]=100*(z.cc_tp/(z.G+z.cc_fp_bad+z.cc_fp_good*z.n_bad/z.n_good)-
                            z.max_tp/(z.G+z.max_fp_bad+z.max_fp_good*z.n_bad/z.n_good))
        cat=z.groupby("cat")[["hit","iou","normal","half","equal_mass"]].mean()
        for lab,mask in [("all",np.ones(len(cat),bool)),
                   ("mvtec_ad",cat.index.str.startswith("mvtec_ad/")),("visa",cat.index.str.startswith("visa/"))]:
            if not mask.any():
                continue
            frame=cat[mask]
            f=z[z.cat.isin(frame.index)]
            assert f.groupby("cat").size().nunique()==1
            effects.append(dict(source=src,bb=b,model=m,domain=lab,cats=len(frame),n=len(f),
                        **frame.mean().to_dict(),opposed_cat=((frame.iou<0)&(frame.hit>0)).sum(),
                        opposed=f.opposite.sum(),half_opposed=f.conflict.sum(),
                        same_nb=f.same_nb.sum(),opp_nb=(f.same_nb&f.opposite).sum(),
                        same=f.same.sum(),opp_same=(f.same&f.opposite).sum(),
                        new=f.new_hits.sum(),previous_silent=f.from_empty.sum(),
                        new_tp=f.first_tp.sum(),all_extra=(f.cc_tp-f.max_tp).sum(),
                        new_half=f.first_half.sum(),vanished=f.vanished.sum()))
    t=pd.DataFrame(effects)
    csvwrite(t,"historical_calibration")
    print(t.query("bb=='DINO-B' and model=='B' and source in ['Core','Real-A']").iloc[:,:17].round(3).to_string(index=False))
    e=read("environment")
    e["local"]=e.D_local-e.A_local
    e["replay"]=e.D_A100-e.A_A100
    e["flip"]=(e.local*e.replay)<0
    e["lib"]=(e.C_A100-e.A_A100)-(e.C_local-e.A_local)
    e["filt"]=(e.F_A100-e.C_A100)-(e.F_local-e.C_local)
    e["cut"]=(e.D_A100-e.F_A100)-(e.D_local-e.F_local)
    e["stable"]=e.D_stable_term-e.A_stable_term
    e["alarm"]=e.D_alarm_term-e.A_alarm_term
    np.testing.assert_allclose(e.lib+e.filt+e.cut,e.replay-e.local,atol=1e-6)
    np.testing.assert_allclose(e.alarm+e.stable,e.replay-e.local,atol=1e-5)
    p=e.groupby(["cat","bb"])[["local","replay"]].mean()
    assert (p.local*p.replay<0).sum()==2 and e.flip.sum()==8
    assert ((e.lib.abs()>e[["filt","cut"]].abs().max(axis=1))&e.flip).sum()==7
    assert ((e.stable.abs()>e.alarm.abs())&e.flip).sum()==7
    csvwrite(e[["cat","bb","seed","local","replay","lib","filt","cut","flip","stable","alarm"]],"environment")
    a=read("external")
    assert len(a)==270 and not a.duplicated(["protocol","cat","bb","seed"]).any()
    assert (a.groupby(["protocol","bb","seed"]).visible.sum()==2128).all()
    assert (a.groupby(["protocol","bb","seed"]).normal.sum()==3674).all()
    c=read("crossed")
    x=c.assign(joint=c.D-c.A,threshold=c.D-c.F)
    tab=x.groupby(["cat","bb"])[["joint","threshold"]].agg(["min","max","mean"])
    tab.columns=["_".join(col) for col in tab.columns]
    csvwrite(tab.reset_index(),"randomness")
    assert (tab.joint_min*tab.joint_max<0).sum()==7 and (tab.threshold_min*tab.threshold_max<0).sum()==1
    r=pd.read_csv(OLD/"rank.csv")
    assert (r["rank"]>0).sum()==42 and r.opposed.sum()==16 and r.n_seeds_opposed.max()<5
    def sign(v):
        return np.sign(v.mask(v.abs()<=1e-9,0)).astype(int)
    quadrants=pd.crosstab(sign(r["rank"]),sign(r.overlap))
    assert quadrants.to_numpy().tolist()==[[22,1,27],[3,29,11],[16,4,22]]
    csvwrite(quadrants.rename_axis("auroc_sign").reset_index(),"rank_directions")
    f=pd.read_csv(OLD/"resolution.csv")
    assert len(f)==5 and (f.diff224<0).all() and (f.diff518<0).all()


def allocation():
    a=read("allocation").query("rule=='cc'").copy()
    a["J"]=100*a.tp/(a["gt"]+a.fp_bad+a.fp_good*a.n_bad/a.n_good)
    a["miss"]=100*a.missed/a.n_bad
    a["far"]=100*a.false_calls/a.n_good
    index=["cat","bb","bank","draw"]
    a=a.set_index([*index,"arm"]).sort_index()
    v=[]
    for k,b,d in [(1,"M","Cal"),(2,"Cal","Cal2")]:
        u,t=a.xs(b,level="arm"),a.xs(d,level="arm")
        assert u.index.equals(t.index)
        p=(t[["J","miss","far"]]-u[["J","miss","far"]]).reset_index()
        p["start"]=k
        p["opposed"]=(p.J>0)&(p.miss>0)
        p["normal_tie"]=(u.false_calls==t.false_calls).to_numpy()
        p["tie"]=p.normal_tie&(u["empty"]==t["empty"]).to_numpy()
        v.append(p)
    obs=pd.concat(v,ignore_index=True)
    assert len(obs)==640
    csvwrite(obs,"resource_pairs")
    results=[]
    for (k,bank),m in obs.groupby(["start","bank"]):
        for axis in ["bb","cat","draw","all"]:
            for name,f in (m.groupby(axis) if axis!="all" else [("all",m)]):
                results.append(dict(start=k,bank=bank,axis=axis,name=name,n=len(f),J=f.J.mean(),miss=f.miss.mean(),
                    far=f.far.mean(),opposed=f.opposed.sum(),equal=f.tie.sum(),equal_conflict=(f.tie&f.opposed).sum()))
    csvwrite(pd.DataFrame(results),"resource_groups")
    q=read("quality")
    assert np.all(q.loss_good==q[["loss"+str(i) for i in range(5,10)]].sum(axis=1))
    q=q.merge(obs,on=[*index,"start"],validate="one_to_one")
    assert (np.sign(q.J)==q.cal_sign).all() and (q.J!=0).all()
    # Repeated transitions, including the same physical image across two banks.
    by_cat=q[["cat","bb","start"]].copy()
    by_cat["lost"]=np.where(q.J>0,q.loss_good,q.gain_good)
    by_cat["gained"]=np.where(q.J>0,q.gain_good,q.loss_good)
    csvwrite(by_cat.groupby(["start","bb","cat"]).sum().reset_index(),"winner_categories")
    v=[]
    for tag,frame in [("all",q),("higher_cal",q[q.J>0]),("higher_fit",q[q.J<0]),("tie",q[q.tie])]:
        for (k,bb),f in list(frame.groupby(["start","bb"]))+[((k,"all"),v) for k,v in frame.groupby("start")]:
            ups=f.J>0
            diff=lambda a,b:np.where(ups,f[a],f[b]).sum()
            v.append(dict(scope=tag,start=k,bb=bb,n=len(f),fixed_loss=f.loss_good.sum(),fixed_gain=f.gain_good.sum(),
                    winner_loss=diff("loss_good","gain_good"),winner_gain=diff("gain_good","loss_good"),
                    winner_risk=diff("loss_at_risk","gain_at_risk"),winner_emitted=diff("loss_same","gain_same")))
    win=pd.DataFrame(v)
    csvwrite(win,"compensation")
    print(win.query("scope=='all' and bb=='all'").to_string(index=False))


if __name__=="__main__":
    original()
    allocation()
