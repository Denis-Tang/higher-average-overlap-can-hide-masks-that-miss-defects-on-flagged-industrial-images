"""Reduce existing reference masks to unordered working-cell counts. Private source only."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from extract_development import RUN,SHA,checked,digest,raster
from records import DATA,CATS,arms


def extract(root,desktop,dest):
    original=root/f"IAD_Decouple_v1_{RUN}_results.zip"
    assert digest(original)==SHA
    m=arms()["M"]
    rows=[]
    with ZipFile(original) as src, ZipFile(root/"第三轮补充实验/IAD_C4_Full.zip") as media, \
            ZipFile(desktop/"IAD_C4_partial.zip") as meta:
        plan=json.loads(src.read("plan.json"))
        tsv=checked(meta,"source/p6_files.tsv",plan["data"])
        index={row["image_sha256"]:row for row in csv.DictReader(io.StringIO(tsv.decode()),delimiter="\t")}
        for cat in CATS:
            for pos,item in enumerate(plan["categories"][cat]["test"]):
                if not index[item]["mask"]:
                    continue
                area,tp,grid=raster(media,index[item])
                rec=m.loc[(cat,0,pos)]
                assert (area.sum(),tp.sum(),grid.sum())==(rec.pixels,rec["gt"],rec.grid)
                # Encoding by the largest cell size keeps all (area, truth) pairs distinct.
                radix=int(area.max())+1
                n=np.bincount((area*radix+tp).ravel())
                for j in np.flatnonzero(n):
                    rows.append((cat,pos,j//radix,j%radix,n[j]))
            print("Cell counts verified",cat,flush=True)
    cells=pd.DataFrame(rows,columns=["cat","pos","area","tp","count"])
    sizes=cells.groupby(["cat","pos"])["count"].sum()
    assert len(sizes)==780 and sizes.eq(224**2).all()
    cells.to_csv(dest/"cells.csv.gz",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("desktop",type=Path)
    ap.add_argument("--out",type=Path,default=DATA)
    q=ap.parse_args()
    extract(q.workspace,q.desktop,q.out)
