"""Post hoc sensitivity to the minimum amount of defect area covered.

Use only the three observed M-based contrasts and the existing native labels.
Counts describe repeated paired observations. Summaries keep all defective
images, including silence. Unlike IoU, coverage does not penalize false area.
"""
import numpy as np
import pandas as pd

from records import DATA, arms, csvwrite
from transitions import paired


def count(mask):
    return int(mask.sum()), int(mask[mask].index.droplevel("draw").nunique())


def crossing_weights(dice_gain, changes, order):
    """T versus M at identical alarms. Larger values of both outcomes are better.

    For mean differences d in Dice and -l in coverage, the difference in
    (1-w)*Dice + w*coverage is d - w*(d+l). Use w=1/4 as a retrospective
    example, not as a fitted or recommended decision rule.
    """
    losses = -changes[["contact", "any_component", "majority"]]
    assert (losses >= 0).all().all()
    cats, draws = paired(losses.assign(dice=dice_gain), order)
    domains = cats.groupby(cats.index.str.split("/").str[0]).mean()
    avg = cats.mean()
    omit = (cats.sum() - cats) / (len(cats) - 1)
    rows = []
    for event in losses:
        def crossing(x):
            # Every reported comparison here has a unique interior crossing.
            assert np.all(x.dice > 0) and np.all(x[event] > 0)
            w = x.dice / (x.dice + x[event])
            np.testing.assert_allclose((1-w)*x.dice, w*x[event], atol=1e-15, rtol=0)
            return w

        def example(x):
            return 100 * (0.75*x.dice - 0.25*x[event])

        boot = crossing(draws)
        delete = crossing(omit)
        lo, hi = np.quantile(boot, [.025, .975])
        ex_lo, ex_hi = np.quantile(example(draws), [.025, .975])
        quantiles = dict(boot_n=len(boot), w_lo=lo, w_hi=hi, omit_min=delete.min(),
                         omit_max=delete.max(), example_lo=ex_lo, example_hi=ex_hi)
        for scope, x in [("all", avg), *domains.iterrows()]:
            rows.append(dict(scope=scope, measure=event, dice_pp=100*x.dice,
                             loss_pp=100*x[event], w=crossing(x), example_pp=example(x),
                             **(quantiles if scope == "all" else {})))
    csvwrite(pd.DataFrame(rows), "tradeoff")


def main():
    runs = arms()
    m = runs["M"]
    m = m[m["gt"] > 0]
    order = pd.MultiIndex.from_frame(pd.read_csv(DATA / "bootstrap_order.csv"))
    summaries, witnesses = [], []
    for key in ("T", "C", "D"):
        new = runs[key].loc[m.index]
        assert new["gt"].equals(m["gt"])
        before = {"contact": m.tp > 0, "majority": 2*m.tp > m["gt"],
                  "any_component": m.covered > 0}
        after = {"contact": new.tp > 0, "majority": 2*new.tp > m["gt"],
                 "any_component": new.covered > 0}
        if key == "T":
            assert (new.tp <= m.tp).all() and (new.covered <= m.covered).all()
        delta = {"fraction": (new.tp-m.tp) / m["gt"]}
        for label in before:
            delta[label] = after[label].astype(int) - before[label].astype(int)
        table = pd.DataFrame(delta, index=m.index)
        bycat, boot = paired(table, order)
        for label in table:
            low, high = np.quantile(100*boot[label], [.025, .975])
            pos, pos_img = count(table[label] > 0)
            neg, neg_img = count(table[label] < 0)
            summaries.append(dict(contrast=key+"-M", measure=label,
                                  pp=100*bycat[label].mean(), lo=low, hi=high,
                                  cat_min=100*bycat[label].min(), cat_max=100*bycat[label].max(),
                                  gained=pos, lost=neg, gain_images=pos_img, loss_images=neg_img))
        z = (m.tp > 0) & (new.tp == 0)
        f = pd.DataFrame({"gt": m["gt"], "tp": m.tp, "dice": m.dice,
                          "fraction": m.tp/m["gt"], "majority": before["majority"],
                          "covered": m.covered, "both_grid_contacts": (m.tp1 > 0) & (m.tp2 > 0),
                          "neither_grid_after": (new.tp1 == 0) & (new.tp2 == 0),
                          "after_alarm": new.k > 0})
        witnesses.append(f.loc[z].reset_index().assign(contrast=key+"-M"))
        if key == "T":
            crossing_weights(new.dice-m.dice, table, order)
            assert not (new.tp > m.tp).any()
            print("T-M loses covered components on observations and images", count(m.covered > new.covered))
            for label, flag in [("all", z), ("majority", before["majority"]),
                                ("any component", before["any_component"]),
                                ("Dice <= .10", m.dice <= .10), ("Dice >= .50", m.dice >= .50),
                                ("both grids", f.both_grid_contacts & f.neither_grid_after)]:
                print(label, count(z & flag))
            print(f.loc[z, ["tp", "dice", "fraction"]].describe())
    result = pd.DataFrame(summaries)
    print(result.to_string(index=False))
    csvwrite(result, "coverage")
    csvwrite(pd.concat(witnesses, ignore_index=True), "lost_contacts")


if __name__ == "__main__":
    main()
