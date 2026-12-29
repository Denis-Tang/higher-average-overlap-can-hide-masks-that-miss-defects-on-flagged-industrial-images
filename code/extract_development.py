"""Optional private extraction. Only decode committed masks and tabulate existing score levels.

Usage: python code/extract_development.py WORKSPACE DESKTOP [--out DIR]
No model, fitting, calibration optimization, or sampling. The default analysis uses
only frozen derived inputs. Optional extraction needs the A100 and source ZIPs.
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "archive/code"))
from paired import ARMS, check_masks, decode, digest, read_npz, unit_name
from score_masks import checked, evaluate

RUN = "A100_5860f524dd81"
SHA = "699af7a26f75a283558d99c614b4bded2ead07144cf84b283313d02ecbc7edd4"
S = 224
# Two row changes, two column changes, and the original comparisons.
EDGES = (("M","B0"), ("M","D"), ("B0","BB"), ("D","BA"), ("AB","BB"),
         ("D","AB"), ("BA","BB"), ("M","T"), ("M","union"), ("M","C"))
cv2.setNumThreads(1)


def raster(z, row):
    """Native area weights and native foreground counts for each grid cell."""
    name = "C4kit/data/"
    with Image.open(io.BytesIO(checked(z,name+row["image"],row["image_sha256"]))) as src:
        w,h = src.size
    fg = np.zeros((h,w),bool)
    if row["mask"]:
        m = Image.open(io.BytesIO(checked(z,name+row["mask"],row["mask_sha256"])))
        fg = np.asarray(m.convert("L")) > 0
        assert fg.shape == (h,w) and fg.any()
    nn = Image.Resampling.NEAREST
    cells = Image.fromarray(np.arange(S*S,dtype=np.int32).reshape(S,S))
    idx = np.asarray(cells.resize((w,h),nn))
    area = np.bincount(idx.ravel(),minlength=S*S).reshape(S,S).astype(np.int32)
    hit = np.bincount(idx[fg],minlength=S*S).reshape(S,S).astype(np.int32)
    grid = np.asarray(Image.fromarray(fg.astype("uint8")).resize((S,S),nn))
    assert area.sum()==fg.size and hit.sum()==fg.sum()
    return area,hit,grid


def keep(binary):
    n, comp = cv2.connectedComponents(binary.astype("uint8"), connectivity=8)
    if n==1:
        return np.zeros_like(binary)
    ok = np.bincount(comp.ravel(),minlength=n)>=25
    ok[0]=False
    return ok[comp]


def counts(m,area,hit):
    ix = np.flatnonzero(m)
    return (ix.size, area.ravel()[ix].sum(), hit.ravel()[ix].sum())


def transfers(cat,draw,arms,fall,all_geo,observed):
    """A donor alarm and a silent recipient. No success criterion enters selection."""
    truth = np.stack([geo[1] for geo in all_geo]).reshape(len(all_geo),-1)
    grids = np.stack([geo[2] for geo in all_geo]).reshape(len(all_geo),-1)
    areas = np.stack([geo[0] for geo in all_geo]).reshape(len(all_geo),-1)
    good = truth.sum(1)>0
    truth_sum, grid_sum = truth.sum(1),grids.sum(1)
    for src,tgt,readout in [("M","C","C_at_M"),("C","M","M_at_C")]:
        select = good & arms[src].any((1,2)) & ~arms[tgt].any((1,2))
        for i in np.flatnonzero(select):
            sel = np.flatnonzero(arms[readout][i])
            tp = truth[:,sel].sum(1)
            k = areas[:,sel].sum(1)
            dice = np.divide(2.*tp,truth_sum+k)
            high = (3*grids[:,sel].sum(1)>=len(sel)+grid_sum)&(tp>0)
            own = observed.loc[(i,readout)]
            assert abs(own.dice-dice[i])<1e-12 and high[i]==(own.iou1>=.5 and own.hit>0)
            others = good.copy()
            others[i]=False
            similar = others & (2*truth_sum>=truth_sum[i]) & (truth_sum<=2*truth_sum[i])
            yield (cat,draw,i,src,int(fall[readout][i]),len(sel),dice[i],int(high[i]),int(tp[i]>0),
                   int(others.sum()),dice[others].mean(),dice[others].max(),int(high[others].any()),
                   int(similar.sum()),dice[similar].mean() if similar.any() else np.nan)


def summarise_draw(src,cat,r,images,geo,kernel,obs,results):
    uid = unit_name(cat,r)
    n = len(images)
    z = read_npz(src.read(f"units/{uid}.npz"))
    masks = check_masks(z,n)
    fall = dict(zip(ARMS,z["fallback"],strict=True))
    test = obs.loc[(cat,r)].sort_index()
    results["silent"].extend(transfers(cat,r,masks,fall,geo,test))
    bank = read_npz(src.read(f"banks/{uid}_F.npz"))
    values = decode(bank,kernel)[:n]
    cal = bank["cal"][:,0]
    assert len(cal)==78
    order = np.argsort(-cal,kind="stable")
    a,b = [int(np.flatnonzero((order<39)==v)[1]+1) for v in (True,False)]
    cuts = cal[order][1:41]
    assert cuts[a-2]==bank["thresholds"][0,0] and cuts[b-2]==bank["thresholds"][1,0]
    assert min(a,b) in (2,3) and 4<=max(a,b)<=41
    results["thresholds"].append([cat,r,a,b,len(set(cal)),*cuts])
    # Ranks 2..41 exhaust the support of a 39-of-78 second-highest cutoff.
    profile = np.zeros((n,40,3),dtype=np.int32)
    for i,(area,hit,grid) in enumerate(geo):
        p = {key:val[i] for key,val in masks.items()}
        raw = values[i]
        for arm in ARMS:
            row = test.loc[(i,arm)]
            assert row["image"]==images[i] and hit.sum()==row["gt"] and grid.sum()==row.grid
            assert area.sum()==row.pixels
            assert counts(p[arm],area,hit)==(row.k,row.marked,row.tp if row["gt"] else 0)
        assert not (p["M"]&~p["B0"]).any() or not (p["B0"]&~p["M"]).any()
        for before,after in EDGES:
            joint = p[before]&p[after]
            if (before,after) in (("D","BA"),("AB","BB")) and not (fall[before][i] or fall[after][i]):
                assert joint.sum()==min(p[before].sum(),p[after].sum())
            results["intersections"].append((cat,r,i,before,after,*counts(joint,area,hit)))
        for j,cut in enumerate(cuts):
            if raw.max()<=cut:
                assert (j+2!=a or not p["M"].any()) and (j+2!=b or not p["B0"].any())
                continue
            retained = keep(raw>cut)
            profile[i,j] = counts(retained,area,hit)
            if j+2 in (a,b):
                assert np.array_equal(retained,p["M" if j+2==a else "B0"])
        small,large = (p["M"],p["B0"]) if a<b else (p["B0"],p["M"])
        if small.any() and hit.any():
            shell = large & ~small
            latent = shell & (raw>cuts[min(a,b)-2])
            _,cc = cv2.connectedComponents(large.astype("uint8"),connectivity=8)
            attached = np.isin(cc,np.unique(cc[small]))
            unattached = shell & ~attached
            results["shells"].append((cat,r,i,int(a<b),*counts(shell,area,hit),
                                      *counts(latent,area,hit),*counts(unattached,area,hit)))
    assert np.all(np.diff(profile,axis=1)>=0)
    results["profiles"].append(profile)


def extract(root,desktop,dest):
    original = root/f"IAD_Decouple_v1_{RUN}_results.zip"
    assert digest(original)==SHA
    audit = ROOT/"tmp"/"native_scores"
    evaluate(original, root/"第三轮补充实验/IAD_C4_Full.zip",
             desktop/"IAD_C4_partial.zip", audit)
    dest.mkdir(parents=True,exist_ok=True)
    obs = pd.read_csv(audit/"outcomes.csv",dtype={"dice":"str","ap":"str"})
    obs[["dice","ap"]] = obs[["dice","ap"]].astype(float)
    obs = obs.set_index(["cat","draw","pos","arm"]).sort_index()
    assert obs.index.is_unique and len(obs)==180300
    results = {k:[] for k in ["thresholds","intersections","shells","profiles","silent"]}
    with ZipFile(original) as src, ZipFile(root/"第三轮补充实验/IAD_C4_Full.zip") as media, \
            ZipFile(desktop/"IAD_C4_partial.zip") as meta:
        plan = json.loads(src.read("plan.json"))
        p = checked(meta,"source/p6_files.tsv",plan["data"])
        index = {row["image_sha256"]:row for row in csv.DictReader(io.StringIO(p.decode()),delimiter="\t")}
        kernel = np.load(io.BytesIO(src.read("basis.npy")),allow_pickle=False)
        for cat,spec in sorted(plan["categories"].items()):
            images = spec["test"]
            geo = [raster(media,index[x]) for x in images]
            for r in range(10):
                summarise_draw(src,cat,r,images,geo,kernel,obs,results)
            print("Verified",cat,len(images),"images x 10",flush=True)
    profiles = np.concatenate(results.pop("profiles"),axis=0)
    assert profiles.shape==(12020,40,3)
    np.savez_compressed(dest/"levels.npz",counts=profiles)
    fields = {
        "thresholds":"cat draw rank_A rank_B distinct "+" ".join("r%d"%i for i in range(2,42)),
        "intersections":"cat draw pos before after cells common common_tp",
        "shells":"cat draw pos A_strict dk dp dt latent_k latent_p latent_t separate_k separate_p separate_t",
        "silent":"cat draw pos donor fallback k dice high hit other_n other_mean other_max any_high matched_n matched_mean"}
    for nm,cols in fields.items():
        pd.DataFrame(results[nm],columns=cols.split()).to_csv(dest/(nm+".csv.gz"),index=False)
    units = obs.reset_index()
    order = units[(units.arm=="M") & (units.draw==0) & (units["gt"]>0)].sort_values(["cat","image"])
    order[["cat","pos"]].to_csv(dest/"bootstrap_order.csv",index=False)
    units.drop(columns=["image"]).to_csv(dest/"development.csv.gz",index=False)
    for nm in ["prototypes","offline","online"]:
        pd.read_csv(audit/(nm+".csv")).to_csv(dest/(nm+".csv"),index=False)
    motion = pd.read_csv(audit/"exchange.csv")
    motion.groupby(["cat","draw","before"])[["cells","in_tp","in_fp","out_tp","out_fp"]].sum().to_csv(dest/"motion.csv")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("desktop",type=Path)
    ap.add_argument("--out",type=Path,default=ROOT/"data")
    q=ap.parse_args()
    extract(q.workspace,q.desktop,q.out)
