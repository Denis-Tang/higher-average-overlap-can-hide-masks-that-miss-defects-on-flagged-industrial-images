"""Recover anonymous, paired summary rows from local archives, without model calls.

The private raw archives are optional. The CSV tables, which have no image IDs,
are sufficient for every analysis in the manuscript.
"""

import argparse
import csv
import io
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from exchange import footprint, paired_changes, repeat_summary

GLOBAL, BALANCED = "patchcore_global_1nn", "tb_stratcore"
MAX, FILTER, CC = "conformal_pixel_max", "conformal_pixel_max_filtered", "cc_conformal"
STAGES = {"A": (GLOBAL, MAX), "C": (BALANCED, MAX), "F": (BALANCED, FILTER), "D": (BALANCED, CC)}
ARMS = {"O": (56, 19), "M": (76, 19), "Cal": (56, 39), "O2": (36, 39), "Cal2": (36, 59)}
STARTS = [(1, "O", "M", "Cal"), (2, "O2", "Cal", "Cal2")]
BB = {
    "dinov2_vitb14": "DINO-B",
    "wide_resnet50_2": "WRN50",
    "dinov2_vits14": "DINO-S",
    "convnext_base": "ConvNeXt",
    "resnet18": "R18",
}


def save(out, name, rows):
    if not rows:
        raise ValueError(f"No rows in {name}")
    with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def rows(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))


def npz(z, name):
    return np.load(io.BytesIO(z.read(name)), allow_pickle=False)


def measure(f, bank, rule, prefix=""):
    pre = prefix + bank + "__"
    gt, label = f[pre + "gt_area"], f[pre + "labels"].astype(bool)
    tp, fp, fn, alarm = (f[pre + rule + "__" + k] for k in ("tp", "fp", "fn", "alarm"))
    assert np.array_equal(tp + fn, gt) and not tp[~label].any()
    assert np.array_equal(tp + fp > 0, alarm)
    return 100 * tp.sum() / (gt + fp).sum(), gt, label, alarm


def p1(old, new, out):
    matched = []
    for file in sorted(k for k in new.namelist() if k.startswith("iad_p1/core/") and k.endswith(".json")):
        orig = "iad_research/results/raw_memory/core/" + file.split("/")[-1]
        lo, hi = json.loads(old.read(orig)), json.loads(new.read(file))
        assert lo["split_manifest_sha256"] == hi["split_manifest_sha256"]
        with npz(old, orig[:-5] + ".per_image.npz") as a, npz(new, file[:-5] + ".per_image.npz") as b:
            for seed in (42, 17, 2026):
                pre = f"s{seed}__"
                r = dict(bb=BB[lo["backbone"]], cat=lo["category"], seed=seed)
                for k, (bank, rule) in {**STAGES, "U": ("patchcore_uniform", CC)}.items():
                    ia, ga, ya, ma = measure(a, bank, rule, pre)
                    ib, gb, yb, mb = measure(b, bank, rule, pre)
                    assert np.array_equal(ga, gb) and np.array_equal(ya, yb)
                    m1, m2 = (j["seeds"][str(seed)]["methods"][bank] for j in (lo, hi))
                    assert m1["K_eff"] == m2["K_eff"]
                    r[k + "_local"], r[k + "_A100"] = ia, ib
                    if k in ("A", "D", "U"):
                        key = pre + bank + "__image_scores"
                        s1, s2 = a[key].astype(float), b[key].astype(float)
                        assert (s1 > 0).all()
                        r[k + "_score_change_pct"] = 100 * np.median(abs(s2 / s1 - 1))
                        r[k + "_alarm_flips"] = (ma != mb).sum()
                        r[k + "_quota_changed"] = int(m1["K_F"] != m2["K_F"])
                        # Partition the environment difference over test positions.
                        stem = pre + bank + "__" + rule + "__"
                        dt = b[stem + "tp"].astype(float) - a[stem + "tp"]
                        df = b[stem + "fp"].astype(float) - a[stem + "fp"]
                        parts = (100 * dt - ia * df) / (gb + b[stem + "fp"]).sum()
                        assert np.isclose(parts.sum(), ib - ia)
                        r[k + "_alarm_term"] = parts[ma != mb].sum()
                        r[k + "_stable_term"] = parts[ma == mb].sum()
                        r[k + "_gate_change"] = int(m1["stratified_active"] != m2["stratified_active"])
                matched.append(r)
    assert len(matched) == 36
    save(out, "environment", matched)


def p2(partial, amended, out):
    plan = json.loads(amended.read("p2/plan.json"))
    assert plan["amendment"] == "P2-v2.1" and plan["confirmatory"] is False
    assert {k: len(v) for k, v in plan["missing_gt"].items()} == {"eraser": 1, "plastic_nut": 2}
    prior = [n for n in partial.namelist() if n.startswith("p2/") and "/seed" in n]
    assert len(prior) == 468 and all(partial.read(n) == amended.read(n) for n in prior)
    cells = []
    for n in sorted(k for k in amended.namelist() if "/seed" in k and k.endswith(".per_image.npz")):
        obj = json.loads(amended.read(n.removesuffix(".per_image.npz") + ".json"))
        r = dict(
            protocol=obj["protocol"],
            cat=obj["category"],
            bb=BB[obj["backbone"]],
            seed=obj["seed"],
            fit=obj["n_fit"],
            cal=obj["n_cal"],
            normal=obj["n_test_normal"],
            visible=obj["n_test_anom_visible"],
        )
        with npz(amended, n) as f:
            for k, (bank, rule) in STAGES.items():
                iou, gt, y, alarm = measure(f, bank, rule)
                assert y.sum() == r["visible"] and (~y).sum() == r["normal"]
                if k == "A":
                    ref = gt, y
                assert np.array_equal(gt, ref[0]) and np.array_equal(y, ref[1])
                r[k] = iou
        cells.append(r)
    assert len({(r["protocol"], r["cat"], r["bb"], r["seed"]) for r in cells}) == len(cells) == 270
    save(out, "external", cells)


def p3_p4(partial, prior, out):
    # Recheck both P4 grids and all stored resampling sensitivities.
    crossed = rows(partial, "previous/previous_p3_cells.csv")
    resolution = rows(partial, "previous/previous_p4_pairs.csv")
    seen = set()
    for path in sorted(prior.namelist()):
        if not path.endswith(".per_image.npz") or not (
            "p3_randomness" in path or "p4_resolution" in path
        ):
            continue
        d = json.loads(prior.read(path.removesuffix(".per_image.npz") + ".json"))
        p3 = "p3_randomness" in path
        if p3:
            (r,) = [
                x
                for x in crossed
                if x["bb"] == d["backbone"]
                and x["cat"] == d["category"]
                and int(x["split"]) == d["split_seed"]
                and int(x["algo"]) == d["algo_seed"]
            ]
        else:
            (r,) = [
                x
                for x in resolution
                if x["cat"] == d["category"]
                and int(x["seed"]) == d["seed"]
                and x["mode"] == "nearest_scaled"
                and x["grid"] == "224"
            ]
        with npz(prior, path) as f:
            if p3:
                for k, (bank, rule) in STAGES.items():
                    assert abs(measure(f, bank, rule)[0] - float(r[k])) < 1e-7
            else:
                assert d["backbone"] == "dinov2_vitb14"
                matched = [x for x in resolution if x["cat"] == r["cat"] and x["seed"] == r["seed"]]
                assert len(matched) == 5
                for x in matched:
                    grid, mode = x["grid"], x["mode"]
                    prefix = "primary_" if mode == "nearest_scaled" else "sensitivity_"
                    for k, tag in (("A", "A_global_max_raw"), ("D", "D_tb_cc_filt")):
                        c = d["grids"][grid][prefix + mode]["combos"][tag]
                        t, v, w = (c[key + "_pixels"] for key in ("tp", "fp", "fn"))
                        score = 100 * t / (t + v + w)
                        col = k + "_" + str(d["input_size"])
                        assert abs(score - float(x[col])) < 1e-7
                        if mode == "nearest_scaled":
                            measured = measure(f, *STAGES[k], "grid" + grid + "__")[0]
                            assert abs(score - measured) < 1e-7
        seen.add(path)
    assert len(seen) == 144 and len(crossed) == 108 and len(resolution) == 90
    for r in crossed:
        r["bb"] = BB[r["bb"]]
    save(
        out,
        "crossed",
        [{k: r[k] for k in ("cat", "bb", "split", "algo", "A", "C", "F", "D")} for r in crossed],
    )
    save(
        out,
        "resolution",
        [
            {k: r[k] for k in ("cat", "seed", "grid", "mode", "A_224", "D_224", "A_518", "D_518")}
            for r in resolution
        ],
    )


def p5(partial, primary, out):
    expected = {(x["category"], x["backbone"]): x for x in rows(partial, "p5/p5_categories.csv")}
    cells = []
    for path in sorted((primary / "raw_memory" / "core").glob("*__*.json")):
        meta = json.loads(path.read_bytes())
        cat, bb = meta["category"], meta["backbone"]
        block = []
        for seed in (42, 17, 2026, 7, 123):
            m = meta["seeds"][str(seed)]["methods"]
            row = dict(cat=cat, bb=BB[bb], seed=seed)
            for name, bank, rule in (("G", GLOBAL, CC), ("B", BALANCED, CC), ("A", GLOBAL, MAX)):
                entry = m[bank]["calibrators"][rule]
                tp, fp, fn = (entry[k + "_pixels"] for k in ("tp", "fp", "fn"))
                row[name] = 100 * tp / (tp + fp + fn)
                if name != "A":
                    row[name + "_auc"] = 100 * m[bank]["ranking"]["image_auroc"]
                row[name + "_emitted"] = 100 * entry["empirical_normal_far"]
                row[name + "_cc25"] = 100 * entry["empirical_cc_review_far"]
            block.append(row)
        gold = expected.pop((cat, bb))
        for suffix, field in [("_auc", "B_G_AUROC_pp"), ("", "B_G_IoU_pp")]:
            contrast = np.mean([r["B" + suffix] - r["G" + suffix] for r in block])
            assert abs(contrast - float(gold[field])) < 1e-7
        cells.extend(block)
    assert not expected and len(cells) == 675
    save(out, "rank", cells)


def miss_bounds(g, a, t, pixels=224**2):
    """Sharp grid-miss range, relaxing shape but retaining per-image predicted area."""
    lo = np.maximum(g + a - pixels, 0)
    hi = np.minimum(g, a)
    assert int(lo.sum()) <= t <= int(hi.sum())
    forced = lo > 0
    capacities = np.sort(hi[(~forced) & (hi > 0)])[::-1]
    max_hits = int(forced.sum()) + min(len(capacities), t - int(lo.sum()))
    gap = t - int(hi[forced].sum())
    extra = 0 if gap <= 0 else int(np.searchsorted(capacities.cumsum(), gap)) + 1
    min_hits = int(forced.sum()) + extra
    return len(g) - max_hits, len(g) - min_hits


def localization_quality(t, f, hit, gt, y, b, c, uniform_gain, uniform_loss):
    """Net changes on the working grid, restricted to transitions on both grids.

    b is the fitting branch, c the calibration branch. A direction of zero is
    a tie. The exact comparison multiplies both weighted unions by n_good.
    """
    m, n = int((~y).sum()), int(y.sum())

    def totals(i):
        return int(t[i].sum()), m * int(gt.sum() + f[i, y].sum()) + n * int(f[i, ~y].sum())

    tb, qb = totals(b)
    tc, qc = totals(c)
    delta = tc * qb - tb * qc
    sign = (delta > 0) - (delta < 0)
    row = dict(cal_sign=sign)
    events = {}
    for label, old, new, uniform in [("loss", b, c, uniform_loss), ("gain", c, b, uniform_gain)]:
        transition = hit[old] & ~hit[new] & (t[old] > 0) & (t[new] == 0)
        den = gt + f[old]
        good = transition & (2 * t[old] >= den)
        low = transition & uniform
        # Sufficient at every background, even outside the observed pair.
        protected = transition & (t[old] >= f[old].astype(np.int64) - f[new])
        assert not np.any(protected & low) and np.all(~good | protected)
        eligible = hit[old] & (t[old] > 0) & (2 * t[old] >= den)
        row[label + "_at_risk"] = int(eligible.sum())
        row[label + "_missed"] = int((y & ~hit[new] & (t[new] == 0)).sum())
        row[label + "_protected"] = int(protected.sum())
        # All eligible transitions have a positive denominator. Include IoU=1
        # in the uppermost bin, and put boundary values in the bin to the right.
        bins = np.minimum(9, (10 * t[old]) // np.maximum(1, den))
        for group, mask in [(label, transition), (label + "_uniform", low)]:
            counts = np.bincount(bins[mask], minlength=10)
            row.update({group + str(k): int(x) for k, x in enumerate(counts)})
        row[label + "_good"] = int(good.sum())
        row[label + "_same"] = int((good & (f[new] > 0)).sum())
        row[label + "_max"] = float((t[old, good] / den[good]).max(initial=0))
        # Add back all these old masks to an otherwise new output.
        u, w = totals(new)
        dt = int(t[old, good].sum())
        df = m * (int(f[old, good].sum()) - int(f[new, good].sum()))
        cost = 100 * m * (w * dt - u * df) / (w * (w + df))
        assert cost > 0 if good.any() else cost == 0
        row[label + "_cost"] = cost
        events[label] = good
    return row, events


def p6(z, out):
    plan = json.loads(z.read("p6/plan.json"))
    index = {tuple(a): pos for pos, a in enumerate(plan["arm_keys"])}
    ref = {
        (r["cat"], r["bb"], int(r["r"]), r["bank"], r["arm"], r["rule"]): r
        for r in rows(z, "p6/c4_arms.csv")
    }
    cells, paths, exact, changes, repeated = [], [], [], [], {}
    native, quality = {}, []
    for fname in sorted(n for n in z.namelist() if n.startswith("p6/rounds/") and n.endswith(".npz")):
        with npz(z, fname) as f:
            meta = json.loads(f["meta"].item())
            tiny, found = f["tiny_regions"], f["tiny_covered"]
            tp, fp, fn, hit, score, tau, cov, reg = (
                f[k] for k in ("tp", "fp", "fn", "hit", "score", "threshold", "covered", "regions")
            )
        cat, bb, r = meta["cat"], meta["bb"], meta["r"]
        draw = plan["samples"][cat][r]
        assert meta["order"] == draw["order"] and meta["seed"] == draw["seed"]
        assert meta["ids"] == plan["test"][cat]
        assert len(set(meta["order"])) == 95 and len(set(meta["ids"])) == len(meta["ids"])
        assert set(meta["ids"]).isdisjoint(meta["order"])
        y, gt = np.asarray(meta["labels"], bool), np.asarray(meta["gt"])
        assert np.array_equal(y, gt > 0) and np.all(tp + fn == gt) and not tp[:, ~y].any()
        assert np.isfinite(tau).all() and np.all(reg == reg[0])
        assert np.all(tiny == tiny[0]) and np.all(found <= tiny) and np.all(cov - found <= reg - tiny)
        emit = tp + fp > 0
        assert not (hit & ~emit).any() and not hit[:, ~y].any()
        common = dict(cat=cat, bb=BB[bb], draw=r)
        for bank in "GB":
            for fit in (36, 56, 76):
                state = meta["banks"][bank + str(fit)]
                assert state["fit_info"]["K_eff"] == len(set(state["chosen"])) == 4096
                assert [s["id"] for s in state["calibration"]] == meta["order"][fit:]
                if bank == "B" and state["reused"]:
                    assert state["chosen"] == meta["banks"]["G" + str(fit)]["chosen"]
            for arm, (fit, ncal) in ARMS.items():
                state = meta["banks"][bank + str(fit)]
                for rule in ("cc", "max", "filtered"):
                    i = index[bank, arm, rule]
                    k = (19 * (ncal + 1) + 19) // 20
                    level = "cc" if rule == "cc" else "max"
                    scores = [s[level] for s in state["calibration"][-ncal:]]
                    assert math.isclose(float(tau[i]), sorted(scores)[k - 1], abs_tol=1e-7)
                    total = int(tp[i].sum())
                    lo, hi = miss_bounds(gt[y], (tp[i] + fp[i])[y], total)
                    n, m = int(y.sum()), int((~y).sum())
                    grid_miss = int((tp[i, y] == 0).sum())
                    assert lo <= grid_miss <= hi
                    test_fp, normal_fp = int(fp[i, y].sum()), int(fp[i, ~y].sum())
                    g = int(gt.sum())
                    far = int(emit[i, ~y].sum())
                    missed = int((~hit[i, y]).sum())
                    cell = dict(
                        **common,
                        bank=bank,
                        arm=arm,
                        rule=rule,
                        fit=fit,
                        cal=ncal,
                        rank=k,
                        active=int(state["fit_info"]["stratified_active"]),
                        n_good=m,
                        n_bad=n,
                        gt=g,
                        tp=total,
                        fp_bad=test_fp,
                        fp_good=normal_fp,
                        false_calls=far,
                        empty=int((~emit[i, y]).sum()),
                        missed=missed,
                        grid_miss=grid_miss,
                        min_miss=lo,
                        max_miss=hi,
                        hit_disagreements=int(((tp[i] > 0) != hit[i]).sum()),
                        regions=int(reg[i].sum()),
                        covered=int(cov[i].sum()),
                        tiny=int(tiny[i].sum()),
                        tiny_covered=int(found[i].sum()),
                        area_iou=100 * np.mean(tp[i, y] / (gt[y] + fp[i, y])),
                    )
                    check = ref.pop((cat, bb, r, bank, arm, rule))
                    for name, value in (
                        ("J", 100 * total / (g + test_fp + n * normal_fp / m)),
                        ("far", 100 * far / m),
                        ("miss", 100 * missed / n),
                        ("image_iou", cell["area_iou"]),
                        ("threshold", tau[i]),
                    ):
                        assert abs(float(check[name]) - float(value)) < 1e-7
                    cells.append(cell)
            # At fit=56, condition on the 39 calibration scores. A 19-subset
            # with maximum at rank j can choose 18 of the j-1 lower ranks.
            record = meta["banks"][bank + "56"]
            distribution = record["exact"]["cc"]["distribution"]
            counts = Counter()
            for j, v in enumerate(sorted(s["cc"] for s in record["calibration"]), 1):
                if j >= 19:
                    counts[v] += math.comb(j - 1, 18)
            assert len(distribution) == len(counts)
            for d in distribution:
                assert counts.pop(d["threshold"]) == d["count"]
                exact.append(
                    dict(
                        **common,
                        bank=bank,
                        multiplicity=d["count"],
                        J=d["J"],
                        miss=d["miss"],
                        far=d["far"],
                    )
                )
            assert not counts
            for start, base, memory, calibration in STARTS:
                for rule in ("cc", "max", "filtered"):
                    a, b, c = [index[bank, x, rule] for x in (base, memory, calibration)]
                    # The base and calibration branch reuse the same library and raw maps.
                    assert np.array_equal(score[a], score[c])
                    strict, loose = (a, c) if tau[a] > tau[c] else (c, a)
                    assert np.all(hit[strict] <= hit[loose]) and np.all(emit[strict] <= emit[loose])
                    o, h, k = hit[a, y], hit[b, y], hit[c, y]
                    cell = dict(
                        **common,
                        bank=bank,
                        start=start,
                        rule=rule,
                        threshold_sign=int(np.sign(tau[c] - tau[a])),
                    )
                    for bits in product((0, 1), repeat=3):
                        field = "h" + "".join(map(str, bits))
                        cell[field] = int(((o == bits[0]) & (h == bits[1]) & (k == bits[2])).sum())
                    for tag, mask, target in (("loss", h & ~k, c), ("gain", ~h & k, b)):
                        silent = ~emit[target, y]
                        below = score[target, y] <= tau[target]
                        assert not np.any(below & ~silent)
                        cell[tag + "_below"] = int((mask & below).sum())
                        cell[tag + "_filtered"] = int((mask & silent & ~below).sum())
                        cell[tag + "_away"] = int((mask & ~silent).sum())
                    if rule == "cc":
                        key = dict(cat=cat, bb=BB[bb], bank=bank, start=start)
                        h, gain, loss = paired_changes(tp[b], fp[b], tp[c], fp[c], gt, hit[b], hit[c], y)
                        changes.extend(dict(**key, draw=r, **v) for v in h)
                        cell.update(footprint(gt, tp[c], ~hit[b] & hit[c], gain, "gain"))
                        cell.update(footprint(gt, tp[b], hit[b] & ~hit[c], loss, "loss"))
                        # Sum aligned native test positions across draws and backbones,
                        # retaining only category totals after the two banks are joined.
                        lost = hit[b] & ~hit[c]
                        half = cov[b] > 0
                        large = cov[b] > found[b]
                        assert not (half & ~hit[b]).any() and np.all(found[b] <= cov[b])
                        qrow, qualified = localization_quality(tp, fp, hit, gt, y, b, c, gain, loss)
                        quality.append(dict(**key, draw=r, **qrow))
                        sign = qrow["cal_sign"]
                        up, down = ("gain", "loss") if sign > 0 else ("loss", "gain")
                        gained = qualified[up] & (sign != 0)
                        dropped = qualified[down] & (sign != 0)
                        i, j = (b, c) if sign > 0 else (c, b)
                        same = emit[c]
                        both_grids = (tp[b] > 0) & (tp[c] == 0)
                        for event, subset in [
                            ("lost", lost),
                            ("uniform", loss),
                            ("half", loss & half),
                            ("large", loss & large),
                            ("same", loss & same),
                            ("large_same", loss & large & same),
                            ("large_grid", loss & large & both_grids),
                            ("large_same_grid", loss & large & same & both_grids),
                            ("win_gained", gained),
                            ("win_dropped", dropped),
                            ("win_dropped_same", dropped & emit[j]),
                            ("win_dropped_large", dropped & (cov[i] > found[i])),
                        ]:
                            arr = native.setdefault((cat, start, event), np.zeros((2, n), int))
                            arr[int(bank == "B")] += subset[y]
                        for tag, vector in [("gain", gain), ("loss", loss)]:
                            k = tuple(dict(**key, event=tag).items())
                            v = repeated.setdefault(k, np.zeros(int(y.sum()), int))
                            v += vector[y]
                        for group, selected in [
                            ("both", hit[b] & hit[c]),
                            ("neither", y & ~hit[b] & ~hit[c]),
                            ("gain", ~hit[b] & hit[c]),
                            ("loss", hit[b] & ~hit[c]),
                        ]:
                            for col, counts in [("tp", tp), ("fp", fp)]:
                                cell[group + "_d" + col] = int(
                                    counts[c, selected].sum() - counts[b, selected].sum()
                                )
                    paths.append(cell)
    assert not ref and len(cells) == 4800 and len(paths) == 1920
    native_rows = []
    for (cat, start, event), (g, b) in sorted(native.items()):
        native_rows.append(
            dict(
                cat=cat,
                start=start,
                event=event,
                n_bad=len(g),
                G_count=g.sum(),
                B_count=b.sum(),
                G_positions=(g > 0).sum(),
                B_positions=(b > 0).sum(),
                either=((g + b) > 0).sum(),
                both=((g > 0) & (b > 0)).sum(),
            )
        )
    save(out, "native", native_rows)
    save(out, "quality", quality)
    save(out, "allocation", cells)
    save(out, "patterns", paths)
    save(out, "allocation_changes", changes)
    save(out, "allocation_repeats", [r for k, v in repeated.items() for r in repeat_summary(dict(k), v)])
    save(out, "subsets", exact)
    overlap = []
    for cat, draws in plan["samples"].items():
        batches = [set(dr["order"]) for dr in draws]
        ratios = [len(a & b) / 95 for i, a in enumerate(batches) for b in batches[:i]]
        assert len(ratios) == 45
        overlap.append(dict(cat=cat, pool=plan["pool"][cat], mean_fraction=np.mean(ratios)))
    save(out, "reuse", overlap)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives", type=Path, required=True, help="Directory with three initial ZIP files")
    ap.add_argument("--p2", type=Path, required=True, help="Complete 270-pair amendment ZIP")
    ap.add_argument("--primary", type=Path, required=True, help="Final primary results directory")
    ap.add_argument("--out", type=Path, required=True, help="Fresh directory for comparison")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (
        ZipFile(args.archives / "IAD_C4_partial.zip") as c4,
        ZipFile(args.archives / "iad_all_results_final1A100.zip") as prior,
        ZipFile(args.archives / "IAD_P0_P1_raw_memory_20261226_160302.zip") as local,
        ZipFile(args.p2) as amended,
    ):
        p1(local, prior, out)
        p2(c4, amended, out)
        p3_p4(c4, prior, out)
        p5(c4, args.primary, out)
        p6(c4, out)
    print("Rebuilt P1 to P6 from paired records.")


if __name__ == "__main__":
    main()
