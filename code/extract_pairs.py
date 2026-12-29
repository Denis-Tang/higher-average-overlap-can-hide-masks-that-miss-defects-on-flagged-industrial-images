"""Read existing historical grid predictions as (reference size, mask size, overlap) pairs.
No new scores. The saved position is local to a test list. Physical IDs are unknown.
"""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd

from records import ROOT,DATA
sys.path.insert(0,str(ROOT/"archive/code"))
from extract import BB, GLOBAL, BALANCED, FILTER, CC, npz

INDEX=["source","cat","bb","model","seed"]


def archived_checks(primary,out):
    """Bounded metadata only. Tests use different denominator and risk definitions."""
    j=json.loads((primary/"verified_metrics.json").read_bytes())
    pooled=j["pooled_normal_permutation_checks"]["randomization_1000perm"]
    assert pooled["seed_detector"]==42 and pooled["n_permutations"]==1000
    rows=[]
    for rule,groups in pooled["macro_summary"]["tb_stratcore"].items():
        for group,g in groups.items():
            rows.append(dict(rule=rule,group=group,n=g["n_categories"],
                             nominal=int(rule[-3:])/100,null=g.get("perm_null_macro_mean")))
    # Suffix 005, 010, 001 refers to 5%, 10%, 1%.
    pd.DataFrame(rows).to_csv(out/"permutation.csv",index=False)
    tiny=j["cc_actionable_utility"]["tiny_defect_categories"]
    pd.DataFrame(dict(cat=tiny)).to_csv(out/"small_categories.csv",index=False)


def extract(primary,p2,out):
    keys=pd.read_csv(ROOT/"archive/data/nested.csv").set_index(INDEX)
    assert keys.index.is_unique
    frames=[]
    done=set()
    references={}
    def add(tag,lab,g,x):
        assert tag not in done
        done.add(tag)
        obs=keys.loc[tag]
        y=lab.astype(bool)
        (t0,f0),(t1,f1)=x
        assert obs.n_bad==y.sum() and obs.n_good==(~y).sum()
        assert not g[~y].any() and obs.G==g.sum()
        assert np.all((t0<=t1)&(t1<=g)&(f0<=f1)&(g+f1<=224**2))
        assert np.array_equal(references.setdefault(tag[:2],(y,g)),(y,g))
        for st,t,f in [("max",t0,f0),("cc",t1,f1)]:
            assert obs[st+"_tp"]==t.sum() and obs[st+"_fp_bad"]==f[y].sum()
            assert obs[st+"_empty"]==((t+f)[y]==0).sum()
        frame=pd.DataFrame(dict(pos=np.flatnonzero(y),g=g[y],p0=(t0+f0)[y],p1=(t1+f1)[y],t0=t0[y],t1=t1[y]))
        frames.append(frame.assign(**dict(zip(INDEX,tag))))

    def memory(f,source,cat,bb,seed,prefix):
        for model,method in [("B",BALANCED),("G",GLOBAL)]:
            start=prefix+method+"__"
            x=[[f[start+k+"__"+c] for c in ["tp","fp"]] for k in (FILTER,CC)]
            add((source,cat,BB[bb],model,seed),f[start+"labels"],f[start+"gt_area"],x)

    for p in sorted((primary/"raw_memory/core").glob("*.per_image.npz")):
        bb,ds,name=p.name.split(".")[0].split("__")
        with np.load(p,allow_pickle=False) as f:
            for seed in (42,17,2026,7,123):
                memory(f,"Core",ds+"/"+name,bb,seed,f"s{seed}__")
    for p in sorted((primary/"raw_trained").glob("*__seed*.json")):
        a=json.loads(p.read_bytes())
        b=a["per_image_common"]
        x=[[np.asarray(a["calibrators"][k]["per_image"][c]) for c in ("tp","fp")] for k in (FILTER,CC)]
        add(("Trained",a["category"],BB[a["backbone"]],a["method"],a["seed"]),
            np.asarray(b["image_labels"]),np.asarray(b["gt_pixel_counts"]),x)
    with ZipFile(p2) as z:
        for name in sorted(p for p in z.namelist() if p.startswith("p2/") and p.endswith(".per_image.npz")):
            _,pool,bb,cat,fn=name.split("/")
            with npz(z,name) as f:
                memory(f,"Real-"+pool,cat,bb,int(fn.split(".")[0][4:]),"")
    assert done==set(keys.index) and len(done)==2133
    df=pd.concat(frames,ignore_index=True)
    assert len(df)==keys.n_bad.sum() and (df.g==0).sum()==keys.vanished.sum()
    print(len(done),"paired cells,",len(df),"repeated observations,",sum(df.g==0),"vanished grid annotations")
    df.to_csv(out/"historic_pairs.csv.gz",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary",type=Path,required=True)
    parser.add_argument("--p2",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=DATA)
    args=parser.parse_args()
    archived_checks(args.primary,args.out)
    extract(args.primary,args.p2,args.out)
