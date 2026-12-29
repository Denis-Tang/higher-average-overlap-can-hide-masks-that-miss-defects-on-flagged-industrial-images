"""Reproduce all reported contrasts without raw images, weights or a GPU."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from extract import STARTS
from identification import delta_interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tables"
PAIR = ["source", "bb", "model"]
UNIT = ["cat", "bb", "draw", "bank", "rule"]
LEVEL = ["start", "bank", "rule"]
DIRECTION = ["iou", "hit", "review", "half", "on_images", "empty_bad"]
EFFECT = [
    "J",
    "miss",
    "far",
    "coverage",
    "empty_bad",
    "wrong",
    "image_iou",
    "grid",
    "rescues",
    "retention",
    "true_area",
    "excess_bad",
    "excess_normal",
]
EPS = 1e-9  # percentage points, only used to classify numerical ties


def read(name):
    return pd.read_csv(ROOT / "data" / (name + ".csv"))


def write(name, df):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g", lineterminator="\n")


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)


def sensitive(x, repeat, measures):
    """Equal-weight summaries of a fully crossed design, preserving pairs."""
    c = x.groupby("cat")[measures].mean()
    r = x.groupby(repeat)[measures].mean()
    assert len(c) > 1 and x.groupby("cat").size().nunique() == 1
    check(c.mean(), r.mean())
    leave = (c.sum() - c) / (len(c) - 1)
    return dict(
        cats=len(c),
        pairs=len(x),
        **c.mean(),
        **leave.min().add_suffix("_loo_min"),
        **leave.max().add_suffix("_loo_max"),
        **r.min().add_suffix("_rep_min"),
        **r.max().add_suffix("_rep_max"),
    )


def interval(r):
    area = r.max_tp + r.max_fp_good + r.max_fp_bad
    growth = r.cc_tp + r.cc_fp_good + r.cc_fp_bad - area
    return delta_interval(
        area + int(r.alt_G),
        growth,
        *[int(getattr(r, k)) for k in ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")],
    )


def calibrators():
    x = read("nested")
    assert not x.duplicated(PAIR + ["cat", "seed"]).any()
    assert (x.new_hits == x.max_miss - x.cc_miss).all()
    assert (x.inactive == (x.cal < 19)).all()
    for tag in ("max", "cc"):

        def m(name):
            return x[tag + "_" + name]

        x[tag + "_iou"] = 100 * m("tp") / (x.G + m("fp_bad") + m("fp_good"))
        x[tag + "_hit"] = 100 * (1 - m("miss") / x.n_bad)
        x[tag + "_review"] = 100 * m("calls") / x.n_good
        x[tag + "_half"] = 100 * m("majority") / x.n_bad
        x[tag + "_empty_bad"] = 100 * m("empty") / x.n_bad
        x[tag + "_on_images"] = m("mean_iou")
        x[tag + "_defect_only"] = 100 * m("tp") / (x.G + m("fp_bad"))
        x[tag + "_equal"] = 100 * m("tp") / (x.G + m("fp_bad") + x.n_bad * m("fp_good") / x.n_good)
    for name in DIRECTION + ["defect_only", "equal"]:
        x[name] = x["cc_" + name] - x["max_" + name]
    x["more_tp"] = x.cc_tp - x.max_tp
    x["extra_bad"] = x.cc_fp_bad - x.max_fp_bad
    x["extra_good"] = x.cc_fp_good - x.max_fp_good
    x["more_calls"] = x.cc_calls - x.max_calls
    x["new_emissions"] = x.max_empty - x.cc_empty
    x["same_normal"] = x.more_calls == 0
    x["same_total"] = x.same_normal & (x.new_emissions == 0)
    assert (
        (x[["hit", "review", "half", "more_tp", "extra_bad", "extra_good", "new_emissions"]] >= 0)
        .all()
        .all()
    )
    q = x.G + x.cc_fp_good + x.cc_fp_bad
    check(x.iou, (100 * x.more_tp - x.max_iou * (x.extra_bad + x.extra_good)) / q)
    x["opposed"] = (x.iou < -EPS) & (x.new_hits > 0)
    for name in ("above10", "above25", "majority"):
        x[name + "_opposed"] = (x.iou < -EPS) & (x["cc_" + name] > x["max_" + name])
    # Intervals are for a fixed pair of reference masks. Real-IAD has no
    # second reference here and does not enter this calculation.
    b = x.dropna(subset=["alt_G"]).copy()
    b["low"], b["high"] = zip(*(interval(r) for r in b.itertuples()))
    check(np.sign(b.low), b.sign_lo)
    check(np.sign(b.high), b.sign_hi)
    b["hit_low"] = 100 * b.recovery_lo / b.n_bad
    b["hit_high"] = 100 * b.recovery_hi / b.n_bad
    b["certain"] = (b.sign_hi < 0) & (b.recovery_lo > 0)
    b["ambiguous"] = (b.sign_lo < 0) & (b.sign_hi > 0)
    write(
        "reference_cells",
        b[
            PAIR
            + [
                "cat",
                "seed",
                "iou",
                "hit",
                "low",
                "high",
                "hit_low",
                "hit_high",
                "opposed",
                "certain",
                "ambiguous",
            ]
        ],
    )
    reduced = []
    for key, g in b.groupby(PAIR):
        o = g[g.opposed]
        reduced.append(
            dict(zip(PAIR, key))
            | dict(g[["low", "high", "hit_low", "hit_high"]].mean())
            | dict(
                opposed=len(o),
                also_certain=o.certain.sum(),
                both_signs=o.ambiguous.sum(),
                categories=o.loc[o.certain, "cat"].nunique(),
                also_invariant=int(g.also_invariant.sum()),
            )
        )
    write("reference", pd.DataFrame(reduced))
    cat = x.groupby(PAIR + ["cat"], as_index=False)[DIRECTION + ["defect_only", "equal"]].mean()
    cat["opposed"] = (cat.iou < -EPS) & (cat.hit > EPS)
    write("calibration_categories", cat)
    out = []
    for key, g in x.groupby(PAIR):
        means = g.groupby("cat")[DIRECTION].mean()
        row = dict(zip(PAIR, key)) | sensitive(g, "seed", DIRECTION)
        row["opposed_categories"] = ((means.iou < -EPS) & (means.hit > EPS)).sum()
        for k in (
            "opposed",
            "above10_opposed",
            "above25_opposed",
            "majority_opposed",
            "new_hits",
            "from_empty",
            "first_half",
            "first_25px",
            "first_tp",
            "more_tp",
            "extra_bad",
            "extra_good",
            "more_calls",
            "new_emissions",
            "inactive",
            "tighter",
        ):
            row[k] = g[k].sum()
        for s in ("same_normal", "same_total"):
            row[s] = g[s].sum()
            row[s + "_opposed"] = g.loc[g[s], "opposed"].sum()
        for k in ("iou", "review", "hit", "half"):
            for tag in ("max", "cc"):
                row[tag + "_" + k] = g[tag + "_" + k].mean()
        row["defect_only"], row["equal"] = g.defect_only.mean(), g.equal.mean()
        out.append(row)
    write("calibration", pd.DataFrame(out))
    return x


def branches():
    a = read("allocation")
    assert not a.duplicated(UNIT + ["arm"]).any()
    a["J"] = 100 * a.tp / (a["gt"] + a.fp_bad + a.n_bad / a.n_good * a.fp_good)
    a["miss"] = 100 * a.missed / a.n_bad
    a["far"] = 100 * a.false_calls / a.n_good
    a["coverage"] = 100 * a.covered / a.regions
    a["empty_bad"] = 100 * a["empty"] / a.n_bad
    a["wrong"] = a.miss - a.empty_bad
    a["image_iou"] = a.area_iou
    a["grid"] = 100 * a.grid_miss / a.n_bad
    a["above"] = a.far > 10
    a["natural"] = 100 * a.tp / (a["gt"] + a.fp_bad + a.fp_good)
    a["defect_only"] = 100 * a.tp / (a["gt"] + a.fp_bad)
    a["disagree"] = 100 * a.hit_disagreements / a.n_bad
    levels = a.groupby(["rule", "bank", "arm"])
    cols = [
        "fit",
        "cal",
        "rank",
        "J",
        "miss",
        "far",
        "coverage",
        "empty_bad",
        "wrong",
        "image_iou",
        "grid",
        "disagree",
        "natural",
        "defect_only",
    ]
    write(
        "arms",
        levels[cols]
        .mean()
        .join(levels.agg(above10=("above", "sum"), max_far=("far", "max"), active=("active", "sum")))
        .reset_index(),
    )

    def which(name):
        return a[a.arm == name].set_index(UNIT).sort_index()

    patterns = read("patterns")
    parts, by_hit = [], []
    for start, base, mem, cal in STARTS:
        o, m, c = [which(k) for k in (base, mem, cal)]
        p = patterns[patterns.start == start].set_index(UNIT).sort_index()
        assert o.index.equals(m.index) and m.index.equals(c.index) and c.index.equals(p.index)
        check(m.n_bad, c.n_bad)
        check(m.n_good, c.n_good)
        check(m["gt"], c["gt"])
        check(m.n_bad, p.filter(regex="^h[01]{3}$").sum(axis=1))
        check(o.missed, p.h000 + p.h001 + p.h010 + p.h011)
        check(m.missed, p.h000 + p.h001 + p.h100 + p.h101)
        check(c.missed, p.h000 + p.h010 + p.h100 + p.h110)
        names = [
            "J",
            "miss",
            "far",
            "coverage",
            "empty_bad",
            "wrong",
            "image_iou",
            "grid",
            "natural",
            "defect_only",
        ]
        d = c[names] - m[names]
        d["start"] = start
        for measure in ("J", "miss", "far"):
            d["cal_" + measure] = c[measure] - o[measure]
            d["fit_" + measure] = m[measure] - o[measure]
        d["rescues"] = 100 * (p.h010 - p.h001) / m.n_bad
        d["retention"] = 100 * (p.h110 - p.h101) / m.n_bad
        check(d.miss, d.rescues + d.retention)
        for tag, total in [("loss", p.h010 + p.h110), ("gain", p.h001 + p.h101)]:
            counts = p[[tag + "_" + k for k in ("below", "filtered", "away")]]
            check(counts.sum(axis=1), total)
            d[counts.columns] = counts.div(m.n_bad, axis=0) * 100
        d["stricter"] = p.threshold_sign > 0
        d["same_calls"] = (m.false_calls == c.false_calls) & (m["empty"] == c["empty"])
        d["identified_grid_loss"] = c.min_miss > m.max_miss
        d["identified_grid_gain"] = m.min_miss > c.max_miss
        # Symmetric, exact product difference: delta(T)=mean(Q)*delta(J)+mean(J)*delta(Q).
        w = m.n_bad / m.n_good
        qc, qm = [f["gt"] + f.fp_bad + w * f.fp_good for f in (c, m)]
        qbar, jbar = (qc + qm) / 2, (c.J + m.J) / 2
        d["true_area"] = 100 * (c.tp - m.tp) / qbar
        d["excess_bad"] = -jbar * (c.fp_bad - m.fp_bad) / qbar
        d["excess_normal"] = -jbar * w * (c.fp_good - m.fp_good) / qbar
        check(d.J, d.true_area + d.excess_bad + d.excess_normal)
        valuation = pd.DataFrame(index=d.index)
        for group in ("both", "neither", "gain", "loss"):
            valuation[group] = (100 * p[group + "_dtp"] - jbar * p[group + "_dfp"]) / qbar
        valuation["normal"] = d.excess_normal
        valuation = valuation.xs("cc", level="rule")
        check(valuation.sum(axis=1), d.J.xs("cc", level="rule"))
        valuation["start"] = start
        by_hit.append(valuation.reset_index())
        d["opposed"] = (d.J > EPS) & (d.miss > EPS)
        d["reverse"] = (d.J < -EPS) & (d.miss < -EPS)
        parts.append(d.reset_index())
    terms = pd.concat(by_hit, ignore_index=True)
    write(
        "transition_terms",
        terms.groupby(["start", "bank", "cat"])[["both", "neither", "gain", "loss", "normal"]]
        .mean()
        .reset_index(),
    )
    e = pd.concat(parts, ignore_index=True)
    rates = EFFECT + [
        "natural",
        "defect_only",
        "fit_J",
        "cal_J",
        "fit_miss",
        "cal_miss",
        "fit_far",
        "cal_far",
        "loss_below",
        "loss_filtered",
        "loss_away",
        "gain_below",
        "gain_filtered",
        "gain_away",
    ]
    cg = e.groupby(LEVEL + ["cat"])[rates].mean()
    write("allocation_categories", cg.reset_index())
    write("allocation_backbones", e.groupby(LEVEL + ["bb"])[rates].mean().reset_index())
    results = []
    for key, g in e.groupby(LEVEL):
        t = cg.loc[key]
        row = dict(zip(LEVEL, key)) | sensitive(g, "draw", EFFECT)
        row.update(g[list(set(rates) - set(EFFECT))].mean().sort_index().to_dict())
        for k in ["stricter", "opposed", "reverse", "identified_grid_loss", "identified_grid_gain"]:
            row[k] = g[k].sum()
        row["opposed_categories"] = ((t.J > EPS) & (t.miss > EPS)).sum()
        h = g[g.same_calls]
        row.update(
            same_calls=len(h),
            same_categories=h.cat.nunique(),
            same_miss=h.groupby("cat").miss.mean().mean(),
            same_J=h.groupby("cat").J.mean().mean(),
        )
        results.append(row)
    write("allocation_contrasts", pd.DataFrame(results))

    ix = ["start", "rule", "cat", "bb", "draw"]
    b, g = [e[e.bank == k].set_index(ix)[rates].sort_index() for k in "BG"]
    pairs = (b - g).reset_index()
    interactions = []
    for (start, rule), h in pairs.groupby(["start", "rule"]):
        t = h.groupby("cat").J.mean()
        bk, gl = [cg.loc[(start, k, rule), "J"] for k in "BG"]
        interactions.append(
            dict(
                start=start,
                rule=rule,
                positive=(t > EPS).sum(),
                negative=(t < -EPS).sum(),
                same_choice=((bk * gl) > 0).sum(),
                **sensitive(h, "draw", ["J", "miss", "far", "coverage"]),
            )
        )
    write("interactions", pd.DataFrame(interactions))
    # Frozen scores, exactly all 19-subsets of the 39 at the shared 56/39 node.
    sub = read("subsets")
    group = ["cat", "bb", "draw", "bank"]
    denom = math.comb(39, 19)
    cols = ["J", "miss", "far"]
    assert (sub.groupby(group).multiplicity.sum() == denom).all()
    sub[cols] = sub[cols].mul(sub.multiplicity / denom, axis=0)
    exact = which("Cal").xs("cc", level="rule")[cols] - sub.groupby(group)[cols].sum()
    assert not exact.isna().any().any()
    write("fixed_library", exact.groupby(["bank", "cat"]).mean().reset_index())
    return e


def exchanges(x):
    """Reconstruct every extremum from anonymized direction counts."""
    from exchange import universal

    config = PAIR + ["cat", "seed"]
    settings = ["start", "bank", "cat", "bb", "draw"]
    p = (
        read("allocation")
        .query("rule=='cc'")
        .set_index(["arm", "bank", "cat", "bb", "draw"])
        .sort_index()
    )
    trans = read("patterns").query("rule=='cc'").set_index(settings).sort_index()
    base = x.set_index(config).sort_index()
    for name, index in (("calibration", config), ("allocation", settings)):
        raw = read(name + "_changes")
        rows = []
        for key, h in raw.groupby(index):
            row = dict(zip(index, key))
            if name == "calibration":
                r = base.loc[key]
                t0, q0 = int(r.max_tp), int(r.G + r.max_fp_bad + r.max_fp_good)
                dt, df = int(r.more_tp), int(r.extra_good + r.extra_bad)
                gains, losses = r.new_hits, 0
                information, truth = r, int(r.G)
                assert h.gain_same.sum() == gains - r.from_empty
            else:
                _, _, mem, cal = STARTS[key[0] - 1]
                r, s = [p.loc[(arm,) + key[1:]] for arm in (mem, cal)]
                m, n = int(r.n_good), int(r.n_bad)
                t0, q0 = int(r.tp) * m, int(r["gt"] + r.fp_bad) * m + int(r.fp_good) * n
                dt = int(s.tp - r.tp) * m
                df = int(s.fp_bad - r.fp_bad) * m + int(s.fp_good - r.fp_good) * n
                v = trans.loc[key]
                gains, losses = v.h001 + v.h101, v.h010 + v.h110
                information, truth = v, int(r["gt"])
            assert h.cases.sum() == r.n_good + r.n_bad
            assert (h.mass @ h.dt, h.mass @ h.df) == (dt, df)
            assert h.gain.sum() == gains and h.loss.sum() == losses
            sides = universal(
                t0, q0, h[["dt", "df"]].to_numpy(), h.mass, h.gain.to_numpy(), h.loss.to_numpy()
            )
            for tag, invert in [("gain", 1), ("loss", -1)]:
                if tag == "loss" and name == "calibration":
                    continue
                oriented = invert * sides
                strong = oriented.max(axis=1) < 0
                possible = oriented.min(axis=1) < 0
                count = h[tag].to_numpy()
                rec = dict(
                    **row,
                    event=tag,
                    transitions=int(count.sum()),
                    always=int(count[strong].sum()),
                    possible=int(count[possible].sum()),
                    never=int(count[~possible].sum()),
                    same=int(h[tag + "_same"].sum()),
                    same_always=int(h.loc[strong, tag + "_same"].sum()),
                    grid_always=int(h.loc[strong, tag + "_grid"].sum()),
                )
                # Swap the entire set of uniformly conflicting images as a block.
                # Positive reward means that losing these hits improves the score.
                mass = h[tag + "_mass"].to_numpy()
                assert np.all((0 <= mass) & (mass <= h.mass.to_numpy()))
                t = int(mass[strong] @ h.loc[strong, "dt"].to_numpy())
                f = int(mass[strong] @ h.loc[strong, "df"].to_numpy())
                rec.update(images=int(r.n_bad), truth=truth)
                for side, u, w in [("old", t0, q0), ("new", t0 + dt - t, q0 + df - f)]:
                    reward = invert * (u * f - w * t)
                    assert w > 0 and w + f > 0 and (reward > 0 if rec["always"] else reward == 0)
                    rec["reward_" + side] = 100 * reward / (w * (w + f))
                for group in ("all", "uniform"):
                    for field in ("gt", "tp", "one", "above_half", "at_least_25"):
                        k = group + "_" + field
                        rec[k] = int(information[tag + "_" + k])
                    assert 0 <= rec[group + "_tp"] <= rec[group + "_gt"] <= truth
                rows.append(rec)
        cells = pd.DataFrame(rows)
        write(name + "_exchanges", cells)
        keys = PAIR if name == "calibration" else ["start", "bank", "event"]
        rep = read(name + "_repeats")
        rep["observations"] = rep.times * rep.positions
        rep["distinct"] = rep.positions * (rep.times > 0)
        rep["twice"] = rep.positions * (rep.times >= 2)
        agg = rep.groupby(keys)[["observations", "distinct", "twice"]].sum()
        counts = ["transitions", "always", "possible", "never", "same", "same_always", "grid_always"]
        cells["affected"] = cells.always > 0
        by = cells.groupby(keys)
        counts += ["images", "truth"] + [k for k in cells if k.startswith(("all_", "uniform_"))]
        summary = by[counts].sum().join(agg).join(by.affected.sum())
        summary = summary.join(by[["reward_old", "reward_new"]].mean())
        summary["categories"] = (
            cells[cells.affected].groupby(keys).cat.nunique().reindex(summary.index, fill_value=0)
        )
        check(summary.observations, summary.always)
        write(name + "_uniform", summary.reset_index())


def native_coverage():
    """Count repeat observations and distinct test positions separately."""
    v = read("native")
    check(v.G_positions + v.B_positions, v.either + v.both)
    assert (v.either <= v.n_bad).all()
    grouped = v.groupby(["start", "event"]).sum(numeric_only=True)
    assert (grouped.n_bad == 780).all()
    t = pd.read_csv(OUT / "allocation_uniform.csv").query("event=='loss'")
    for r in t.itertuples():
        for label, count in (("lost", r.transitions), ("uniform", r.always), ("same", r.same_always)):
            assert grouped.loc[(r.start, label), r.bank + "_count"] == count
    write("native", grouped.reset_index())


def compensation(e):
    """Orient complete pairs by their pooled score and count transitions both ways."""
    index = ["start", "bank", "cat", "bb", "draw"]
    x = read("quality").set_index(index).sort_index()
    a = e.query("rule=='cc'").set_index(index).sort_index()
    events = pd.read_csv(OUT / "allocation_exchanges.csv")
    assert x.index.is_unique and x.index.equals(a.index)
    check(x.cal_sign, np.sign(a.J))
    out = pd.DataFrame(index=x.index)
    out["higher_cal"] = x.cal_sign > 0
    out["higher_fit"] = x.cal_sign < 0
    out["ties"] = x.cal_sign == 0
    out["margin"] = a.J.abs()
    out["same_counts"] = a.same_calls
    for k in ("loss", "gain"):
        pairs = events[events.event == k].set_index(index).sort_index()
        assert pairs.index.equals(x.index)
        check(x[[k + str(i) for i in range(5, 10)]].sum(axis=1), x[k + "_good"])
        check(x[[k + "_uniform" + str(i) for i in range(10)]].sum(axis=1), pairs.grid_always)
        assert not x[[k + "_uniform" + str(i) for i in range(5, 10)]].to_numpy().any()
        assert (x[k + "_same"] <= x[k + "_good"]).all()
    bins = [str(i) for i in range(10)] + ["_uniform" + str(i) for i in range(10)]
    for side, positive, negative in [("lost", "loss", "gain"), ("gained", "gain", "loss")]:
        for field in bins + ["_good", "_same", "_cost", "_max", "_at_risk", "_missed", "_protected"]:
            out[side + field] = (
                x[positive + field] * out.higher_cal + x[negative + field] * out.higher_fit
            )
        out[side + "_cells"] = out[side + "_good"] > 0
        out[side + "_cal_higher"] = out[side + "_good"] * out.higher_cal
        out[side + "_fit_higher"] = out[side + "_good"] * out.higher_fit
        out[side + "_matched"] = out[side + "_good"] * out.same_counts
    for k in ("lost", "gained"):
        assert (out[k + "_good"] <= out[k + "_at_risk"]).all()
        assert (out[k + "_good"] <= out[k + "_missed"]).all()
        assert (out[k + "_good"] <= out[k + "_protected"]).all()
    out["fit_to_cal_lost"] = x.loss_good
    out["fit_to_cal_gained"] = x.gain_good
    out["fit_at_risk"] = x.loss_at_risk
    out["fit_missed"] = x.gain_missed
    out["cal_minus_fit"] = a.J
    write(
        "compensation_cells",
        out.reset_index().drop(columns=[k + d for k in ("lost", "gained") for d in bins]),
    )
    group = out.groupby(level=["start", "bank"])
    result = group.sum()
    for field in ("lost_max", "gained_max"):
        result[field] = group[field].max()
    for field in ("margin", "lost_cost", "gained_cost", "cal_minus_fit"):
        result[field] = group[field].mean()
    n = pd.read_csv(OUT / "native.csv").set_index(["start", "event"])
    for (start, bank), r in result.iterrows():
        for field, label in [
            ("lost_good", "win_dropped"),
            ("lost_same", "win_dropped_same"),
            ("gained_good", "win_gained"),
        ]:
            assert r[field] == n.loc[(start, label), bank + "_count"]
    write("compensation", result.reset_index())


def supplements(x):
    # P1. D-A = (C-A) + (F-C) + (D-F) within each setting.
    p = read("environment")
    for label, left, right in (
        ("joint", "D", "A"),
        ("library", "C", "A"),
        ("filter", "F", "C"),
        ("threshold", "D", "F"),
    ):
        for tag in ("local", "A100"):
            p[label + "_" + tag] = p[left + "_" + tag] - p[right + "_" + tag]
        p[label] = p[label + "_A100"] - p[label + "_local"]
    p["flip"] = p.joint_local * p.joint_A100 < 0
    check(p.joint, p.library + p["filter"] + p.threshold)
    check(p.joint, p.D_alarm_term + p.D_stable_term - p.A_alarm_term - p.A_stable_term)
    p["stable"] = p.D_stable_term - p.A_stable_term
    p["changed"] = p.D_alarm_term - p.A_alarm_term
    write(
        "environment_flips",
        p.loc[
            p.flip,
            [
                "cat",
                "bb",
                "seed",
                "joint_local",
                "joint_A100",
                "library",
                "filter",
                "threshold",
                "changed",
                "stable",
            ],
        ],
    )
    changes = p.groupby(["bb", "cat"])[["joint_local", "joint_A100"]].mean()
    core = read("rank")
    external = read("external")
    crossed = read("crossed")
    for table in (external, crossed):
        table["joint"] = table.D - table.A
        table["library"] = table.C - table.A
        table["filter"] = table.F - table.C
        table["threshold"] = table.D - table.F
        check(table.joint, table.library + table["filter"] + table.threshold)
    out = []
    for (protocol, bb), h in external.groupby(["protocol", "bb"]):
        alt = x[(x.source == "Real-" + protocol) & (x.bb == bb) & (x.model == "B")]
        m = h.merge(alt, on=["cat", "bb", "seed"], validate="one_to_one", suffixes=("", "_n"))
        assert len(m) == len(h) == 45
        check(m.D, m.cc_iou)
        check(m.F, m.max_iou)
        out.append(
            dict(
                protocol=protocol,
                bb=bb,
                positive_categories=(h.groupby("cat").joint.mean() > EPS).sum(),
                **sensitive(h, "seed", ["joint", "library", "filter", "threshold"]),
            )
        )
    write("external", pd.DataFrame(out))

    # Balanced two-way decomposition of variation for fixed 3 x 3 grids.
    # One observation per cell, so remainder is not a pure error estimate.
    var = []
    for (bb, cat), h in crossed.groupby(["bb", "cat"]):
        assert len(h) == 9 and not h.duplicated(["split", "algo"]).any()
        for target in ("joint", "threshold"):
            r = h.pivot(index="split", columns="algo", values=target).to_numpy()
            s = r.mean(axis=1, keepdims=True) - r.mean()
            t = r.mean(axis=0, keepdims=True) - r.mean()
            u = r - r.mean() - s - t
            check(r.var(), s.var() + t.var() + u.var())
            var.append(
                dict(
                    bb=bb,
                    cat=cat,
                    target=target,
                    mean=r.mean(),
                    lo=r.min(),
                    hi=r.max(),
                    split=s.var(),
                    algorithm=t.var(),
                    remainder=u.var(),
                )
            )
    write("crossed", pd.DataFrame(var))
    resolution = read("resolution")
    r = resolution.groupby(["grid", "mode"])[["A_224", "D_224", "A_518", "D_518"]].mean()
    r["diff224"], r["diff518"] = r.D_224 - r.A_224, r.D_518 - r.A_518
    r["gainA"], r["gainD"] = r.A_518 - r.A_224, r.D_518 - r.D_224
    write("resolution", r.reset_index())

    for bank in "BG":
        other = x[(x.source == "Core") & (x.model == bank)]
        m = core.merge(other, on=["cat", "bb", "seed"], validate="one_to_one", suffixes=("", "_n"))
        assert len(m) == len(core) == 675
        check(m[bank], m.cc_iou)
        check(m[bank + "_cc25"], m.cc_review)
    core["joint"] = core.B - core.A
    core["rank"] = core.B_auc - core.G_auc
    core["overlap"] = core.B - core.G
    core["opposed"] = (core["rank"] > EPS) & (core.overlap < -EPS)
    q = core.groupby(["bb", "cat"])
    ranks = q[["rank", "overlap", "joint"]].mean().join(q.opposed.sum().rename("n_seeds_opposed"))
    ranks["opposed"] = (ranks["rank"] > EPS) & (ranks.overlap < -EPS)
    write("rank", ranks.reset_index())
    print(
        f"P1: {p.flip.sum()}/{len(p)} sign changes, "
        f"{(changes.joint_local * changes.joint_A100 < 0).sum()}/{len(changes)} after seed averaging."
    )
    print(
        "P1 median within-cell score change (%)",
        p.filter(like="score_change").median().round(5).to_dict(),
    )
    print(
        f"P5: {(ranks['rank'] > EPS).sum()} rank increases, {ranks.opposed.sum()} paired with lower IoU, "
        f"{(ranks.n_seeds_opposed == 5).sum()} on all five seeds."
    )
    core["dataset"] = core.cat.str.split("/").str[0]
    main = core[core.bb == "DINO-B"]
    scope = ["A", "G", "B", "joint", "overlap", "rank"]
    summary = main.groupby("dataset")[scope].mean()
    summary.loc["all"] = main[scope].mean()
    write("original", summary.reset_index())


def context(x):
    ev = read("events")
    p = ev.groupby(["bank", "rule"])[["any_pixel", "emitted", "cc25", "iou"]].mean()
    for k in "BG":
        c = x[(x.source == "Core") & (x.bb == "DINO-B") & (x.model == k)]
        for tag, rule in [("max", "pmax_conformal_filt"), ("cc", "cc_conformal")]:
            check(p.loc[(k, rule), "emitted"], c[tag + "_review"].mean())
            check(p.loc[(k, rule), "iou"], c[tag + "_iou"].mean())
    write("events", p.reset_index())
    m = read("matching")
    assert (m.upper_far <= m.G_far + EPS).all()
    check(m.exact_far, m.G_far)
    m["dataset"] = m.cat.str.split("/").str[0]
    a = []
    for dataset in ("all", "mvtec_ad", "visa"):
        for finite in (False, True):
            h = m if dataset == "all" else m[m.dataset == dataset]
            if finite:
                h = h[h.finite == 1]
            a.append(
                dict(
                    dataset=dataset,
                    finite_only=finite,
                    n=len(h),
                    upper_short=(h.upper_far < h.G_far - EPS).sum(),
                    **h.drop(columns=["cat", "dataset", "finite"]).mean(),
                )
            )
    write("matching", pd.DataFrame(a))
    s = read("shift")
    s["dataset"] = s.cat.str.split("/").str[0]
    s["exceeds"] = s.far > (100 * s.alpha + EPS)
    keys = ["dataset", "alpha", "policy"]
    rows = []
    for name, table in [("all_categories", s), ("finite_comm_only", s[s.sufficient == 1])]:
        t = table.groupby(keys)
        q = (
            t[["far", "iou", "off"]]
            .mean()
            .join(t.agg(n=("cat", "size"), above=("exceeds", "sum"), worst=("far", "max")))
            .reset_index()
        )
        q["scope"] = name
        rows.append(q)
    df = pd.concat(rows)
    write("policies", df)
    ix = ["dataset", "alpha", "scope"]
    intervals = read("shift_intervals")
    for col, metric in [("iou", "delta_cal_pixel_iou"), ("far", "delta_cc_far")]:
        q = df.pivot(index=ix, columns="policy", values=col)
        shifts = intervals[(intervals.metric == metric) & (intervals.dataset != "overall_27")].set_index(
            ix
        )
        check(q.prospective_triggered - q.static_frozen, shifts.loc[q.index, "mean"])


if __name__ == "__main__":
    x = calibrators()
    e = branches()
    exchanges(x)
    native_coverage()
    compensation(e)
    supplements(x)
    context(x)
    labels = read("lattices")
    print(
        "Label records:",
        labels[["n", "annotated", "unequal", "altered_count", "xor_pixels"]].sum().to_dict(),
    )
    print(
        f"Checked {len(x)} calibration pairs and {len(e)} allocation pairs including sensitivity rules."
    )
