"""Optional, private. Reduce the saved maps to spatial membership frequencies.

Call with the two paths used by extract_development.py. No network or models.
Only cell multiplicities are saved for the shared-target calculation. A single
figure uses a derived score map, two predictions and a reference contour mask.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import pandas as pd

from extract_development import (RUN,S,SHA,ARMS,checked,check_masks,decode,digest,
                                 keep,raster,read_npz,unit_name)
from records import DATA,CATS,arms
from shared import agreement


def partition(small,large,area,truth):
    """Partition a looser shell by the number of retained strict components it meets."""
    _,a=cv2.connectedComponents(small.astype("uint8"),connectivity=8)
    n,b=cv2.connectedComponents(large.astype("uint8"),connectivity=8)
    assert not (small&~large).any()
    found=np.unique(a[small].astype("int64")*n+b[small])
    parents=np.bincount(found%n,minlength=n)
    assert len(found)==a.max()
    row={}
    for tag,cond in zip(["new","single","merged"],[parents==0,parents==1,parents>1]):
        ok=large&~small&cond[b]
        row[tag+"_p"]=int(area[ok].sum())
        row[tag+"_t"]=int(truth[ok].sum())
    return row


def tie(raw,k,area,hit):
    """Full upper and lower level sets on either side of a straddling plateau."""
    unique=np.unique(raw)
    l,r=0,len(unique)
    while r-l>1:
        mid=(l+r)//2
        if keep(raw>=unique[mid]).sum()>=k:
            l=mid
        else:
            r=mid
    forced=keep(raw>unique[l])
    extra=keep(raw>=unique[l])&~forced
    need=int(k-forced.sum())
    assert 0<need<extra.sum()
    # Group pixels that have identical (native area, true area) counts.
    cell,cnt=np.unique(np.stack([area[extra],hit[extra]],1),axis=0,return_counts=True)
    return [[need,int(area[forced].sum()),int(hit[forced].sum()),int(a),int(t),int(n)]
            for (a,t),n in zip(cell,cnt)]


def extract(root,desktop,dest):
    original=root/f"IAD_Decouple_v1_{RUN}_results.zip"
    assert digest(original)==SHA
    eligible=agreement(arms()).query("illustration == 1").iloc[0]
    sums=np.load(DATA/"levels.npz",allow_pickle=False)["counts"]
    ptr=0
    spans=[0]
    parts=[]
    keys=[]
    ties=[]
    split=[]
    with ZipFile(original) as src, ZipFile(root/"第三轮补充实验/IAD_C4_Full.zip") as media, \
            ZipFile(desktop/"IAD_C4_partial.zip") as meta:
        plan=json.loads(src.read("plan.json"))
        tsv=checked(meta,"source/p6_files.tsv",plan["data"])
        index={row["image_sha256"]:row for row in csv.DictReader(io.StringIO(tsv.decode()),delimiter="\t")}
        kernel=np.load(io.BytesIO(src.read("basis.npy")),allow_pickle=False)
        for cat in CATS:
            images=plan["categories"][cat]["test"]
            n=len(images)
            geo={i:raster(media,index[item]) for i,item in enumerate(images) if index[item]["mask"]}
            born={i:np.full((10,S,S),40,"uint8") for i in geo}
            for r in range(10):
                uid=unit_name(cat,r)
                z=read_npz(src.read(f"units/{uid}.npz"))
                m=check_masks(z,n)
                flags=z["fallback"][ARMS.index("D")]
                F=read_npz(src.read(f"banks/{uid}_F.npz"))
                field=decode(F,kernel)[:n]
                A=decode(read_npz(src.read(f"banks/{uid}_FA.npz")),kernel)[:n] if flags.any() else None
                cal=F["cal"][:,0]
                cuts=np.sort(cal)[::-1][1:41]
                a,b=F["thresholds"][:2,0]
                for i,(area,truth,grid) in geo.items():
                    expected=sums[ptr+i]
                    # First retained rank for each cell fully determines a nested chain.
                    u=born[i][r]
                    for j in np.flatnonzero(np.diff(np.r_[0,expected[:,0]])>0):
                        opened=keep(field[i]>cuts[j])
                        assert np.all((u==40)|opened)
                        u[opened&(u==40)]=j
                    for wt,j in [(None,0),(area,1),(truth,2)]:
                        v=np.bincount(u.ravel(),weights=None if wt is None else wt.ravel(),minlength=41)
                        assert np.array_equal(v[:-1].cumsum(),expected[:,j])
                    sm,lg=m["M"][i],m["B0"][i]
                    if a<b:
                        sm,lg=lg,sm
                    if sm.any():
                        split.append(dict(cat=cat,draw=r,pos=i,**partition(sm,lg,area,truth)))
                    if flags[i]:
                        k=int(m["M"][i].sum())
                        ties.extend([[cat,r,i,*entry] for entry in tie(A[i],k,area,truth)])
                    if (cat,r,i)==(eligible["cat"],eligible.draw,eligible.pos):
                        def dice(mask):
                            return 2*truth[mask].sum()/(truth.sum()+area[mask].sum())
                        np.savez_compressed(dest/"example.npz",field=field[i],strict=sm,loose=lg,
                            gt=grid,dice_strict=dice(sm),dice_loose=dice(lg),
                            tau_strict=max(a,b),tau_loose=min(a,b))
                ptr+=n
            for i,(area,truth,grid) in geo.items():
                flat=born[i].reshape(10,-1).T
                valid=flat.min(1)<40
                sig,ix=np.unique(flat[valid],axis=0,return_inverse=True)
                mult=np.bincount(ix.ravel(),weights=area.ravel()[valid]).astype("int32")
                assert (mult>0).all()
                spans.append(spans[-1]+len(sig))
                parts.append((sig,mult))
                keys.append([CATS.index(cat),i])
            print(cat,len(geo),"defect images,",spans[-1],"cumulative patterns",flush=True)
    assert len(keys)==780 and len(split)==4962 and ptr==12020
    np.savez_compressed(dest/"patterns.npz",key=np.array(keys),ptr=np.array(spans),
                        rank=np.concatenate([e[0] for e in parts]),n=np.concatenate([e[1] for e in parts]))
    pd.DataFrame(split).to_csv(dest/"components.csv.gz",index=False)
    pd.DataFrame(ties,columns="cat draw pos need forced_p forced_t a t n".split()).to_csv(
        dest/"tie_counts.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("desktop",type=Path)
    ap.add_argument("--out",type=Path,default=DATA)
    q=ap.parse_args()
    extract(q.workspace,q.desktop,q.out)
