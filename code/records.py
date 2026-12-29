"""Input keys and weights for retrospective analyses."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT / "data"
OUT=ROOT / "output/tables"
OLD=ROOT / "archive/output/tables"
KEYS=["cat","draw","pos"]
CATS=["mvtec_ad/bottle","mvtec_ad/capsule","mvtec_ad/carpet","mvtec_ad/screw",
      "visa/candle","visa/capsules","visa/cashew","visa/pcb1"]


def csvwrite(frame, name, index=False):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT/(name+".csv"),index=index,float_format="%.12g",lineterminator="\n")


def arms():
    obs=pd.read_csv(DATA/"development.csv.gz",dtype={s:"str" for s in ("dice","ap","iou1","iou2")})
    for col in ("dice","ap","iou1","iou2"):
        obs[col]=obs[col].astype(float)
    assert len(obs)==180300 and not obs.duplicated([*KEYS,"arm"]).any()
    x={a:d.set_index(KEYS).sort_index() for a,d in obs.groupby("arm")}
    assert len(x)==15
    m=x["M"]
    assert len(m)==12020 and (m["gt"]>0).sum()==7800
    assert list(m.index.unique("cat"))==CATS
    assert m.groupby(level=["cat","pos"]).size().eq(10).all()
    for arm,d in x.items():
        assert m.index.equals(d.index) and m["gt"].equals(d["gt"])
        use=m["gt"]>0
        np.testing.assert_allclose(2*d.tp[use]/(d.marked[use]+d["gt"][use]),d.dice[use],atol=1e-14)
        assert (d.hit[use]==(d.tp[use]>0)).all()
    for donor, group in dict(M=["D","AB","union","Fprime","cut_ties","remove_gain","C_at_M"],
                             T=["Dt"],B0=["BA","BB"],C=["M_at_C"]).items():
        for a in group:
            assert x[donor].k.equals(x[a].k)
    assert (m.k>=x["T"].k).all() and ((m.k>0)==(x["T"].k>0)).all()
    return x


def weights(m):
    """Defect observations only. Common index weights preserve the original denominators."""
    return 1./(len(CATS)*m.groupby(level="cat").k.transform("size"))


def mean(y,w):
    return np.average(np.asarray(y),weights=np.asarray(w)) if len(w) else np.nan


def subgroups(m,full=False):
    c,d=m.index.get_level_values("cat"),m.index.get_level_values("draw")
    yield "all","all",np.ones(len(c),bool)
    for domain in ["visa","mvtec_ad"]:
        yield "domain",domain,c.str.startswith(domain+"/")
    for cat in CATS:
        yield "cat",cat,c==cat
        if full:
            yield "omit",cat,c!=cat
    for k in range(10):
        yield "draw",str(k),d==k
        if full:
            yield "omit_draw",str(k),d!=k
    if full:
        yield "omit_two","bottle_capsule",~c.isin(CATS[:2])
        for cat in CATS:
            for k in range(10):
                yield "unit",f"{cat}/{k:02d}",(c==cat)&(d==k)
