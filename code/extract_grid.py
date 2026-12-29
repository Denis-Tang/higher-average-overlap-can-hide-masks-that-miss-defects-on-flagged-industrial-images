"""Count TP under two existing reference conventions at archived score levels."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from extract_development import (RUN,S,SHA,checked,decode,digest,keep,
                                 read_npz,unit_name)
from records import DATA,CATS,arms


def extract(root,desktop,dest):
    original=root/f"IAD_Decouple_v1_{RUN}_results.zip"
    assert digest(original)==SHA
    x=arms()
    m=x["M"]
    prof=np.load(DATA/"levels.npz",allow_pickle=False)["counts"]
    i0=0
    values=[]
    cuts=pd.read_csv(DATA/"thresholds.csv.gz").set_index(["cat","draw"])
    with ZipFile(original) as src, ZipFile(root/"第三轮补充实验/IAD_C4_Full.zip") as media, \
            ZipFile(desktop/"IAD_C4_partial.zip") as meta:
        plan=json.loads(src.read("plan.json"))
        tsv=checked(meta,"source/p6_files.tsv",plan["data"])
        index={row["image_sha256"]:row for row in csv.DictReader(io.StringIO(tsv.decode()),delimiter="\t")}
        kernel=np.load(io.BytesIO(src.read("basis.npy")),allow_pickle=False)
        for cat in CATS:
            images=plan["categories"][cat]["test"]
            labels={}
            for pos,h in enumerate(images):
                ref=index[h]
                if not ref["mask"]:
                    continue
                mask=checked(media,"C4kit/data/"+ref["mask"],ref["mask_sha256"])
                with Image.open(io.BytesIO(mask)) as im:
                    fg=(np.asarray(im.convert("L"))>0).astype(np.uint8)
                pil=np.asarray(Image.fromarray(fg).resize((S,S),Image.Resampling.NEAREST))
                cv=cv2.resize(fg,(S,S),interpolation=cv2.INTER_NEAREST)
                rec=m.loc[(cat,0,pos)]
                assert (int(fg.sum()),pil.sum(),cv.sum())==(rec["gt"],rec.grid,rec.alt)
                labels[pos]=(pil.astype(bool),cv.astype(bool))
            for r in range(10):
                unit=unit_name(cat,r)
                frozen=read_npz(src.read(f"banks/{unit}_F.npz"))
                score=decode(frozen,kernel)
                tau=np.sort(frozen["cal"][:,0])[::-1][1:41]
                ranks=cuts.loc[(cat,r)]
                for pos,(pil,cv) in labels.items():
                    sizes=prof[i0+pos,:,0]
                    tp=np.zeros((40,2),dtype=np.int32)
                    # Equal counts on a nested chain imply identical masks.
                    starts=np.flatnonzero(np.diff(np.r_[0,sizes])>0)
                    for j,end in zip(starts,np.r_[starts[1:],40]):
                        pred=keep(score[pos]>tau[j])
                        assert pred.sum()==sizes[j]
                        tp[j:end]=[pred[pil].sum(),pred[cv].sum()]
                    for arm,rank in [("M",ranks.rank_A),("B0",ranks.rank_B)]:
                        obs=x[arm].loc[(cat,r,pos)]
                        assert tuple(tp[int(rank)-2])==(obs.tp1,obs.tp2)
                    values.append(tp)
                i0+=len(images)
            print(cat,len(values),flush=True)
    assert i0==12020 and len(values)==7800
    np.savez_compressed(dest/"grid_levels.npz",tp=np.stack(values))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("desktop",type=Path)
    ap.add_argument("--out",type=Path,default=DATA)
    args=ap.parse_args()
    extract(args.workspace,args.desktop,args.out)
