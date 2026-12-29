"""Audit the change of calibration statistic with the same area filter on both arms.

Only existing count records are used. The separate mask check reproduces the two
recorded ground-truth loaders. No trained model or test-time optimization is run.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from exchange import footprint, paired_changes, repeat_summary
from extract import BALANCED, BB, CC, FILTER, GLOBAL, npz, save
from identification import alternative_bounds, invariant_alternative


def summarize(y, gt, strict, loose, alt=None):
    t0, f0 = strict
    t1, f1 = loose
    assert not (gt[~y].any() or t0[~y].any() or t1[~y].any())
    # The inclusion is a property of area opening at nested thresholds.
    # Count inequalities are necessary checks, not a spatial replay.
    assert np.all((0 <= t0) & (t0 <= t1) & (t1 <= gt))
    assert np.all((0 <= f0) & (f0 <= f1) & (f1 + gt <= 224**2))
    recovered = (t0 == 0) & (t1 > 0)
    row = dict(
        n_good=int((~y).sum()),
        n_bad=int(y.sum()),
        G=int(gt.sum()),
        vanished=int((gt[y] == 0).sum()),
        first_tp=int(t1[recovered].sum()),
        new_hits=int(recovered.sum()),
        from_empty=int((recovered & (f0 == 0)).sum()),
        first_half=int((recovered & (2 * t1 > gt)).sum()),
        first_25px=int((recovered & (t1 >= 25)).sum()),
    )
    for tag, t, f in (("max", t0, f0), ("cc", t1, f1)):
        area = t + f
        assert not np.any((area > 0) & (area < 25))
        for name, val in [
            ("tp", t.sum()),
            ("fp_good", f[~y].sum()),
            ("fp_bad", f[y].sum()),
            ("calls", (f[~y] > 0).sum()),
            ("empty", (area[y] == 0).sum()),
            ("miss", (t[y] == 0).sum()),
            ("majority", (2 * t[y] > gt[y]).sum()),
            ("above10", (10 * t[y] > gt[y]).sum()),
            ("above25", (4 * t[y] > gt[y]).sum()),
            ("mean_iou", 100 * np.mean(t[y] / np.maximum(1, gt[y] + f[y]))),
        ]:
            row[tag + "_" + name] = float(val) if name == "mean_iou" else int(val)
    h, gain, loss = paired_changes(t0, f0, t1, f1, gt, t0 > 0, t1 > 0)
    assert not loss.any()
    row.update(footprint(gt, t1, recovered, gain, "gain"))
    if alt is not None:
        params = (gt, alt[0], alt[1], t0, f0, t1 - t0, f1 - f0)
        row.update(alternative_bounds(*params))
        row["also_invariant"] = int((gain & invariant_alternative(*params)).sum())
    return row, h, gain[y]


def array_row(f, prefix, alt=None):
    y, g = f[prefix + "labels"].astype(bool), f[prefix + "gt_area"]
    vals = [[f[prefix + key + "__" + col] for col in ("tp", "fp")] for key in (FILTER, CC)]
    for key, (t, _) in zip((FILTER, CC), vals):
        assert np.array_equal(t + f[prefix + key + "__fn"], g)
    return summarize(y, g, *vals, alt=alt)


def resize_audit(primary):
    """Compare spatial masks under exactly the archived Pillow and OpenCV conventions."""
    import cv2
    from PIL import Image

    root = primary.parent
    sp = root / "data" / "splits"
    splits = [
        json.loads((sp / f"splits_seed{s}.json").read_bytes())["categories"]
        for s in (42, 17, 2026, 7, 123)
    ]
    audit, reference = [], {}
    for cat in sorted(splits[0]):
        test = splits[0][cat]["test"]
        assert all(s[cat]["test"] == test for s in splits)
        labels = np.array([rec["label"] for rec in test])
        pa, ca, xor, iou, inter = [], [], [], [], []
        for rec in test:
            if not rec.get("mask"):
                assert rec["label"] == 0
                pa.append(0)
                ca.append(0)
                inter.append(0)
                continue
            with Image.open(root / rec["mask"]) as im:
                gray = im.convert("L")
                a = np.asarray(gray.resize((224, 224), Image.Resampling.NEAREST)) > 0
                b = cv2.resize(np.asarray(gray), (224, 224), interpolation=cv2.INTER_NEAREST) > 0
            pa.append(int(a.sum()))
            ca.append(int(b.sum()))
            inter.append(int((a & b).sum()))
            xor.append(int((a ^ b).sum()))
            iou.append((a & b).sum() / max(1, (a | b).sum()))
        assert len(xor) == sum(labels)
        reference[cat] = (labels, np.asarray(pa), np.asarray(ca), np.asarray(inter))
        audit.append(
            dict(
                cat=cat,
                n=len(test),
                annotated=len(xor),
                unequal=sum(x > 0 for x in xor),
                altered_count=sum(x != y for x, y in zip(pa, ca)),
                n_pillow=sum(pa),
                n_opencv=sum(ca),
                xor_pixels=sum(xor),
                mean_iou=np.mean(iou),
            )
        )
    return audit, reference


def audit_rule(row, method, fit):
    f, c = (method["calibrators"][key] for key in (FILTER, CC))
    n = c["n_cal"]
    off = n < 19
    for tag, r in (("max", f), ("cc", c)):
        assert r["n_cal"] == n and r["alpha"] == 0.05 and r["a_min"] == 25
        assert r["mask_mode"] == "actionable_filtered"
        assert r["infinite_threshold"] == off
        assert row[tag + "_tp"] == r["tp_pixels"]
        assert row[tag + "_fp_good"] + row[tag + "_fp_bad"] == r["fp_pixels"]
    assert off or c["threshold"] <= f["threshold"]
    row.update(
        fit=fit,
        cal=n,
        inactive=int(off),
        active_bank=method.get("stratified_active"),
        tighter=int(not off and c["threshold"] < f["threshold"]),
    )


def recover(primary, p2, out):
    rows, changes, repeated = [], [], {}

    def add(source, cat, bb, model, seed, result, meta, fit):
        q, h, witness = result
        audit_rule(q, meta, fit)
        group = dict(source=source, cat=cat, bb=bb, model=model)
        key = dict(**group, seed=seed)
        rows.append(dict(**key, **q))
        changes.extend(dict(**key, **r) for r in h)
        counts = repeated.setdefault(tuple(group.items()), np.zeros(len(witness), int))
        counts += witness

    audit, ref = resize_audit(primary)
    for path in sorted((primary / "raw_memory/core").glob("*.per_image.npz")):
        bb, ds, name = path.name.split(".")[0].split("__")
        cat = ds + "/" + name
        lab, areas, other, inter = ref[cat]
        meta = json.loads(path.with_name(path.name.replace(".per_image.npz", ".json")).read_bytes())[
            "seeds"
        ]
        with np.load(path, allow_pickle=False) as f:
            for seed in (42, 17, 2026, 7, 123):
                for model, method in (("B", BALANCED), ("G", GLOBAL)):
                    prefix = f"s{seed}__{method}__"
                    assert np.array_equal(lab, f[prefix + "labels"])
                    assert np.array_equal(areas, f[prefix + "gt_area"])
                    q = array_row(f, prefix, (other, inter))
                    it = meta[str(seed)]
                    add("Core", cat, BB[bb], model, seed, q, it["methods"][method], it["n_train"])
    for path in sorted((primary / "raw_trained").glob("*__seed*.json")):
        d = json.loads(path.read_bytes())
        y = np.asarray(d["per_image_common"]["image_labels"], bool)
        gt = np.asarray(d["per_image_common"]["gt_pixel_counts"])
        lab, other, areas, inter = ref[d["category"]]
        assert np.array_equal(lab, y) and np.array_equal(areas, gt)
        args = []
        for key in (FILTER, CC):
            event = d["calibrators"][key]
            assert event["a_min"] == 25 and event["alpha"] == 0.05
            x = event["per_image"]
            assert np.array_equal(np.asarray(x["tp"]) + x["fn"], gt)
            args.append((np.asarray(x["tp"]), np.asarray(x["fp"])))
        q = summarize(y, gt, *args, alt=(other, inter))
        add("Trained", d["category"], BB[d["backbone"]], d["method"], d["seed"], q, d, d["n_train"])
    orders = {}
    with ZipFile(p2) as z:
        for name in sorted(
            n for n in z.namelist() if n.startswith("p2/") and n.endswith(".per_image.npz")
        ):
            _, protocol, bb, cat, filename = name.split("/")
            seed = int(filename.split(".")[0][4:])
            d = json.loads(z.read(name.replace(".per_image.npz", ".json")))
            assert orders.setdefault(cat, d["test_rel"]) == d["test_rel"]
            with npz(z, name) as f:
                for model, method in (("B", BALANCED), ("G", GLOBAL)):
                    q = array_row(f, method + "__")
                    add("Real-" + protocol, cat, BB[bb], model, seed, q, d["methods"][method], d["n_fit"])
    assert len(rows) == 2 * 675 + 243 + 2 * 270
    save(out, "nested", rows)
    save(out, "lattices", audit)
    save(out, "calibration_changes", changes)
    save(out, "calibration_repeats", [r for k, v in repeated.items() for r in repeat_summary(dict(k), v)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--p2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recover(args.primary, args.p2, args.out)
