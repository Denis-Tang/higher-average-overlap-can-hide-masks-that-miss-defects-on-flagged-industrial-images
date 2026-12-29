"""Optional controlled archive read. Keep the L4 sensitivity series separate."""
from pathlib import Path
from collections import Counter
import hashlib
import io
import json
from zipfile import ZipFile
import csv
import sys
import pandas as pd
import numpy as np
from records import DATA


def main(root,desktop):
    from replay_counts import audit, mask_getter, other_labels, thresholds
    path=root/"IAD_P6_SENSITIVITY_ONLY_L4_e58d6bded22f_A54.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="919007b14909afb25a3944d676f1949261b63936e807340b7c65e569cd74c2b2"
    scope=[]
    audit(desktop/"IAD_C4_partial.zip",None,scope)
    assert len(scope)==234
    pd.DataFrame(scope).to_csv(DATA/"g4_scope.csv",index=False)
    rows=[]
    bounds=[]
    with ZipFile(path) as z,ZipFile(desktop/"IAD_C4_partial.zip") as old,ZipFile(root/"第三轮补充实验/IAD_C4_Full.zip") as full:
        for name in ("banks","summary","observations"):
            (DATA/("l4_"+name+".csv")).write_bytes(z.read("sensitivity/"+name+".csv"))
        get=mask_getter(old,full)
        plan=json.loads(old.read("p6/plan.json"))
        manifest=csv.DictReader(io.StringIO(old.read("source/p6_files.tsv").decode()),delimiter="\t")
        labels={x["image"] for x in manifest if x["mask"]}
        obs=pd.read_csv(DATA/"l4_observations.csv")
        for key,chunk in obs.groupby("key"):
            with np.load(io.BytesIO(z.read(f"sensitivity/A/{key}.npz")),allow_pickle=False) as a:
                cal=np.sort(a["cal"][:,0])[::-1]
                assert len(np.unique(cal))==59
                maps=dict(zip(a["pos"],a["maps"]))
            changes=Counter()
            ranks=np.zeros(59,dtype=int)
            for pos,v in chunk.groupby("position"):
                assert (v.duplicate==0).sum()==1
                row=v.loc[v.duplicate==0].iloc[0].to_dict()
                ids=plan["test"][row["cat"]]
                fg=get(ids[pos])
                others=(get(y) for y in ids if y!=ids[pos] and y in labels)
                stats=other_labels(row,maps[pos],fg,others)
                rows.append(dict(key=key,position=pos,**stats))
                thresholds(maps[pos],fg,cal,len(v),changes,ranks)
            for b in (2,3,4):
                now=best=0
                for value,change in sorted(changes.items(),reverse=True):
                    if value<=cal[b]:
                        break
                    now+=change
                    best=max(best,now)
                bounds.append(dict(key=key,max_alarms=b,oracle=best,rank=int(ranks[b])))
    pd.DataFrame(rows).to_csv(DATA/"l4_wrong.csv",index=False)
    pd.DataFrame(bounds).to_csv(DATA/"l4_threshold.csv",index=False)
    print(pd.DataFrame(rows).sum(numeric_only=True))
    print(pd.DataFrame(bounds).groupby("max_alarms").sum(numeric_only=True))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
