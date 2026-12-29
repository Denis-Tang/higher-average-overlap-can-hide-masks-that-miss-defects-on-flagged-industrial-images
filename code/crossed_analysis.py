"""Crossed fixed-budget readouts, exact edit bounds and shell geometry."""
import numpy as np
import pandas as pd

from identities import crossed, dice_range, nested_change
from records import DATA, KEYS, arms, subgroups, weights, mean, csvwrite
from shared import agreement

EDGES=[("D","BA"),("AB","BB"),("D","AB"),("BA","BB"),("M","B0"),("M","D"),("B0","BB")]
ORDER=["D","AB","BA","BB"]


def edge(table,x,a,b):
    s=x[a]
    t=x[b]
    ab=table.xs((a,b),level=["before","after"]).loc[s.index]
    g=s["gt"].to_numpy()
    p=s.marked.to_numpy()
    q=t.marked.to_numpy()
    c=ab.common.to_numpy()
    lo,hi=dice_range(p,q,c,g,s.pixels.to_numpy())
    y=(t.dice-s.dice).to_numpy()
    assert np.all((y<=hi+2e-13)&(y>=lo-2e-13))
    v=(s.dice+t.dice).to_numpy()/2
    den=g+(p+q)/2
    np.testing.assert_allclose(y,(2*(t.tp-s.tp)-v*(q-p))/den,atol=2e-13)
    paid=np.maximum(abs(lo),abs(hi))
    gross=(t.tp+s.tp-2*ab.common_tp).to_numpy()
    assert np.all((gross>=0)&(gross<=p+q-2*c))
    return pd.DataFrame(dict(dice=abs(y),capacity=paid,edit=(p+q-2*c)/den,
                            true_edit=2*gross/den,tp_net=2*abs((t.tp-s.tp).to_numpy())/den,
                            denom=abs(v*(q-p))/den,area=(p!=q).astype(float),
                            equal=(p+q==2*c).astype(float),tp_shift=gross))


def matched(x,frames,w,ok):
    """Support check only. Balance the edge distributions by category and edit bound."""
    q=[]
    for i,h in enumerate(frames[:4]):
        z=h[ok].copy()
        z["w"]=w[ok]/(2*w[ok].sum())
        z["cat"]=x.index.get_level_values("cat")[ok]
        z["axis"]="row" if i<2 else "col"
        q.append(z)
    v=pd.concat(q)
    report=[]
    for measure in ["capacity","edit"]:
        for unit in [.1,.05,.025,.01]:
            v["bin"]=np.floor(v[measure]/unit).astype(int)
            z=v.assign(y=v.dice*v.w,e=v[measure]*v.w)
            g=z.groupby(["cat","bin","axis"])[["w","y","e"]].sum().unstack("axis").dropna()
            mass=g.w.min(axis=1)
            record=dict(scale=measure,width=unit,cells=len(g),support=mass.sum())
            for axis in ["row","col"]:
                record[axis]=100*mean(g.y[axis]/g.w[axis],mass)
                record[axis+"_exposure"]=100*mean(g.e[axis]/g.w[axis],mass)
            report.append(record)
    return report


def cross(x):
    m=x["M"]
    a,b=m.k.to_numpy()>0,x["B0"].k.to_numpy()>0
    w=weights(m).to_numpy()
    fallback=np.stack([x[s].fallback>0 for s in ORDER]).any(0)
    table=pd.read_csv(DATA/"intersections.csv.gz").set_index([*KEYS,"before","after"]).sort_index()
    details=[edge(table,x,k,j) for k,j in EDGES]
    both=a&b
    clean=both&~fallback
    zones=dict(all=np.ones_like(a),both=both,clean=clean,either=a|b,discord=a^b,exceptions=both&fallback)
    cells=np.stack([x[s].dice.to_numpy() for s in ORDER])
    u,v,t=crossed(*cells)
    row,col=np.maximum(abs(u),abs(t)),np.maximum(abs(v),abs(t))
    np.testing.assert_allclose((u*u+v*v+t*t)/4,cells.var(0),atol=1e-14)
    np.testing.assert_allclose(row,(details[0].dice+details[1].dice)/2,atol=1e-14)
    np.testing.assert_allclose(col,(details[2].dice+details[3].dice)/2,atol=1e-14)
    grid=np.stack([(2*x[s].tp1/(m.grid+x[s].k)).fillna(0).to_numpy() for s in ORDER])
    ug,vg,tg=crossed(*grid)
    raw=m.index.to_frame(index=False)
    raw=raw.assign(both=both.astype(int),fallback=fallback.astype(int),weight=w,
                  row_pp=row*100,col_pp=col*100,u=u*100,v=v*100,w=t*100,
                  row_cap=50*(details[0].capacity+details[1].capacity),
                  col_cap=50*(details[2].capacity+details[3].capacity),
                  row_edit=.5*(details[0].edit+details[1].edit),col_edit=.5*(details[2].edit+details[3].edit))
    csvwrite(raw,"crossed_cases")
    records=[]
    for cohort,include in zones.items():
        for scope,name,s in subgroups(m,cohort in ("both","clean")):
            q=s&include
            if not q.any():
                continue
            def av(z):
                return mean(np.asarray(z)[q],w[q])
            energy=np.array([av(k*k) for k in (u,v,t)])
            avg=energy.sum()
            parts=np.divide(energy,avg,out=np.zeros_like(energy),where=avg>0)
            record=dict(cohort=cohort,scope=scope,name=name,n=q.sum(),wt=w[q].sum(),fall=fallback[q].sum(),
                row_pp=100*av(row),col_pp=100*av(col),row_grid=100*av(np.maximum(abs(ug),abs(tg))),
                col_grid=100*av(np.maximum(abs(vg),abs(tg))),row_larger=100*av(row>col),
                u_pp=100*av(u),v_pp=100*av(v),w_pp=100*av(t),
                u_abs=100*av(abs(u)),v_abs=100*av(abs(v)),w_abs=100*av(abs(t)),
                u_rms=100*np.sqrt(energy[0]),v_rms=100*np.sqrt(energy[1]),w_rms=100*np.sqrt(energy[2]),
                row_pct=100*parts[0],col_pct=100*parts[1],interaction_pct=100*parts[2],
                cal_pp=100*av(details[4].dice),A_pp=100*av(details[5].dice),B_pp=100*av(details[6].dice))
            for nm,i in [("row",0),("col",2)]:
                for key in ["capacity","edit","equal","area","tp_net","true_edit","denom"]:
                    record[nm+"_"+key]=50*(av(details[i][key])+av(details[i+1][key]))
                record[nm+"_util"]=100*record[nm+"_pp"]/record[nm+"_capacity"] if record[nm+"_capacity"] else np.nan
            records.append(record)
    tab=pd.DataFrame(records)
    csvwrite(tab,"crossed")
    balanced=[]
    for tag,s in [("both",both),("clean",clean)]:
        balanced.extend(dict(cohort=tag,**z) for z in matched(m,details,w,s))
    csvwrite(pd.DataFrame(balanced),"support")
    print(tab.loc[tab.scope=="all",["cohort","n","row_pp","col_pp","row_pct","col_pct",
             "interaction_pct","row_capacity","col_capacity","row_util","col_util"]].round(3).to_string(index=False))


def shells(x):
    h=pd.read_csv(DATA/"shells.csv.gz").set_index(KEYS).sort_index()
    extra=pd.read_csv(DATA/"components.csv.gz").set_index(KEYS).sort_index()
    assert extra.index.equals(h.index)
    h=h.join(extra)
    a,b=x["M"].loc[h.index],x["B0"].loc[h.index]
    assert (h.new_p==h.separate_p).all() and (h.new_t==h.separate_t).all()
    assert (h.dp==h.new_p+h.single_p+h.merged_p).all()
    assert (h.dt==h.new_t+h.single_t+h.merged_t).all()
    w=weights(x["M"]).loc[h.index]
    w=w/w.sum()
    tight=lambda name: a[name].where(h.A_strict==1,b[name])
    loose=lambda name: b[name].where(h.A_strict==1,a[name])
    y=loose("dice")-tight("dice")
    g=a["gt"]
    np.testing.assert_allclose(y,nested_change(tight("tp"),tight("marked"),h.dt,h.dp,g),atol=1e-14)
    exposed=h.dp>0
    scale=h.dp/(g+loose("marked"))
    change=h.dt/h.dp-tight("dice")/2
    np.testing.assert_allclose(y[exposed],2*scale[exposed]*change[exposed],atol=1e-14)
    con={k:(2*h[k+"_t"]-tight("dice")*h[k+"_p"])/(g+loose("marked")) for k in ["single","merged","new","latent"]}
    np.testing.assert_allclose(con["single"]+con["merged"]+con["new"],y,atol=1e-14)
    z=h.index.to_frame(index=False)
    z=z.assign(w=w.to_numpy(),expansion=scale.to_numpy(),density_margin=change.to_numpy(),pp=y.to_numpy()*100,
               newly_separate=(h.new_p>0).to_numpy(),merged=(h.merged_p>0).to_numpy(),latent=(h.latent_p>0).to_numpy())
    csvwrite(z,"shell_cases")
    rows=[]
    groups=dict(all=h.dp>=0,changed=exposed,gain=y>0,loss=y<0,same=y==0,
            single_only=(h.new_p+h.merged_p==0)&exposed,has_new=h.new_p>0,has_merge=h.merged_p>0,
            has_latent=h.latent_p>0,single_no_latent=(h.new_p+h.merged_p+h.latent_p==0)&exposed,
            low=scale<=.1,medium=(scale>.1)&(scale<=.3),high=scale>.3)
    for cat in a.index.unique("cat"):
        groups[cat]=a.index.get_level_values("cat")==cat
    for name,q in groups.items():
        if not q.any():
            continue
        av=lambda s:mean(s[q],w[q])
        row=dict(group=name,n=q.sum(),mass=w[q].sum(),positive=(y[q]>0).sum(),negative=(y[q]<0).sum(),
                 signed=100*av(y),abs_pp=100*av(abs(y)),share=100*(w[q]@abs(y[q]))/(w@abs(y)),
                 scale=av(scale),new_hits=((loose("hit")>tight("hit"))&q).sum())
        for tag,c in con.items():
            row[tag+"_signed"]=100*av(c)
            row[tag+"_abs"]=100*av(abs(c))
            row[tag+"_mass"]=av(h[tag+"_p"])/av(h.dp) if av(h.dp)>0 else 0
        row["attached_only_abs"]=100*av(abs(y-con["new"]-con["merged"]))
        rows.append(row)
    out=pd.DataFrame(rows)
    csvwrite(out,"shells")
    print(out[["group","n","abs_pp","signed","share"]].head(10).round(3).to_string(index=False))


if __name__=="__main__":
    raw=arms()
    csvwrite(agreement(raw),"agreement")
    x={k:v[v["gt"]>0] for k,v in raw.items()}
    cross(x)
    shells(x)
