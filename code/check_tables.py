"""Check every numeric result cell in the twelve SI tables against the analysis.

Column sequences follow the LaTeX table headers. No estimates are stored here.
"""
import re
import numpy as np
import pandas as pd
from records import ROOT,OLD,OUT


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def values(df,columns):
    return df[columns.split()].to_numpy()


def expected():
    yield "tab-sn5-contrasts",values(read("intervals").query("contrast!='contact'"),"pp lo hi")
    s=read("silent")
    s=s[(s.ties=="unambiguous")&((s.scope=="all")|((s.name=="no_screw")&(s.donor=="either")))]
    yield "tab-supp-note6-a100",values(s,"n images contact high other_high only_own conditional_pp wrong_pp matched_other_pp image_above image_below")
    e=read("environment").query("flip")
    yield "tab:p1-flips",values(e,"seed local replay lib filt cut")
    a=pd.read_csv(OLD/"allocation_contrasts.csv").query("rule=='cc'")
    yield "tab-s8-g4",values(a,"J miss far coverage opposed")
    r=read("conditional_ranges").set_index(["domain","measure"])
    keys=["integrated_total","integrated_common_signed","integrated_entry_signed",
          "integrated_common_signed_given","integrated_common_abs_given","row_pp","col_pp",
          "edge_ratio","within_size","spatial_first","dice"]
    pairs=[(domain,k) for domain in ["all","mvtec_ad","visa"] for k in (keys if domain=="all" else [keys[0],keys[3]])]
    yield "tab-supp-note-9",values(r.loc[pairs],"estimate lo hi delete_min delete_max")
    t=read("transitions").query("group=='all'").set_index("contrast").loc[["loose-strict","T-M","C-M","D-M"]]
    yield "tab:contactshift",values(t,"alarm touch entry_dice exit_dice found_dice missed_dice retained_dice net overlap_term area_term")
    yield "tab-marginal-pairing",values(read("cancellation"),"dice max_dice contact max_contact high max_high deficit share")
    x=read("alarm_condition").set_index("contrast").loc[["loose-strict","C-M"]].copy()
    x[["weight","top_share"]]*=100
    yield "tab-supp-alarm-cond",values(x,"weight categories units top_share false_alarm alarm net touch high class_equal_net")
    lim=read("limit_counts")
    yield "tab:hidden",[[g.mixed_below.iloc[2],g.at_least.iloc[2],*g.below] for _,g in lim.groupby("target",sort=False)]
    l=read("loss_ranges").query("domain=='all'").set_index("metric")
    def interval(key):
        return l.loc[key,["estimate","lo","hi"]]
    rows=[[l.at["declines","estimate"],l.at["losses","estimate"],100,*interval("conditional")]]
    for prefix,ceiling in [("chain_","chain_best"),("","pair_best"),("","ceiling_shift"),("cell_","cell_best")]:
        rows.append([l.at[prefix+"forced","estimate"],l.at[prefix+"minimum","estimate"],
                     *interval(prefix+"fraction" if prefix else "loss_fraction"),*interval(ceiling)])
    yield "tab:damage",rows
    yield "tab:forced-transitions",values(t,"high_gained high_lost high_floor high_forced lost_forced floor_fraction")
    yield "tab:historic-drops",values(read("historical_loss"),"n_common increment common_shift net losses minimum loss_fraction")


def check():
    blocks={}
    for path in (ROOT/"text").glob("si*.tex"):
        for table in re.findall(r"\\begin\{table\}.*?\\end\{table\}",path.read_text("utf8"),re.S):
            label=re.search(r"\\label\{([^}]+)\}",table)[1]
            assert label not in blocks
            lines=table.split(r"\midrule",1)[1].split(r"\bottomrule")[0].splitlines()
            blocks[label]=[line.split("&") for line in lines if "&" in line and not line.startswith(r"\multicolumn")]
    counts=0
    errors=[]
    for label,results in expected():
        lines=blocks.pop(label)
        assert len(lines)==len(results),(label,len(lines),len(results))
        for line,row in zip(lines,results):
            cells=line[2 if label in ("tab:p1-flips","tab-s8-g4") else 1:]
            printed=re.findall(r"[+-]?\d+(?:\.\d+)?|--",re.sub(r"(?<=\d),(?=\d{3}\b)",""," ".join(cells)))
            assert len(printed)==len(row),(label,cells,printed,row)
            for item,x in zip(printed,row):
                if item=="--":
                    assert np.isnan(x)
                    continue
                places=len(item.partition(".")[2])
                if not abs(float(item)-x)<=.5*10**(-places)+1e-10:
                    errors.append((label,line[0],item,float(x)))
                counts+=1
    assert not blocks
    if errors:
        raise ValueError(errors)
    print("Matched",counts,"printed numeric results in all SI tables, to displayed precision.")


if __name__=="__main__":
    check()
