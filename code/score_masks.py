"""Score archived A100 masks, without fitting, inference or new predictions.

Metrics are from the original evaluate_a100.py and decoupling.py. Paths are
provided by extract_development, which first checks the accepted file digest.
This is a measurement of saved masks, not a replacement for blind acceptance.
"""
import csv
import hashlib
from io import BytesIO, StringIO
import json
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from replay_counts import axis, SIDE, opened
from paired import (ARMS, BANKS, FIT, PATCH, TIMES, check_masks, decode, read_npz, require, unit_name)


def checked(z, key, expected):
    raw = z.read(key)
    assert hashlib.sha256(raw).hexdigest() == expected, key
    return raw


def native_outcome(mask, truth):
    """Native Dice, contact and marked area on a defective image, including silence."""
    mask, truth = np.asarray(mask, dtype=bool), np.asarray(truth, dtype=bool)
    if not truth.any():
        raise ValueError("Normal images have separate alarm and area outcomes")
    lifted = mask[np.ix_(axis(truth.shape[0]), axis(truth.shape[1]))]
    tp = int((lifted & truth).sum())
    area = int(lifted.sum())
    return 2 * tp / (area + int(truth.sum())), tp > 0, area


def native_ap(scores, truth):
    """Non-interpolated AP on nearest-lifted scores, pooling equal values as one level."""
    if scores.shape != (SIDE, SIDE) or not np.isfinite(scores).all() or not truth.any():
        raise ValueError("Need a finite score grid and a nonempty native mask")
    # Count the native pixels represented by each grid point without sorting a full-size lift.
    y, x = map(axis, truth.shape)
    count = np.outer(np.bincount(y, minlength=SIDE), np.bincount(x, minlength=SIDE)).ravel()
    yy, xx = np.nonzero(truth)
    positives = np.bincount(y[yy] * SIDE + x[xx], minlength=scores.size)
    order = np.argsort(scores.ravel())[::-1]
    order = order[count[order] > 0]
    end = np.r_[np.diff(scores.ravel()[order]) != 0, True]
    tp = positives[order].cumsum()[end]
    total = count[order].cumsum()[end]
    return float(np.sum(np.diff(tp, prepend=0) * (tp / total)) / tp[-1])


def manifest(plan, partial):
    with ZipFile(partial) as old:
        original = json.loads(old.read("p6/plan.json"))
        require(plan["source"] == original["stamp"], "P6 data lineage mismatch")
        raw = checked(old, "source/p6_files.tsv", plan["data"])
    rows = list(csv.DictReader(StringIO(raw.decode()), delimiter="\t"))
    by_id = {r["image_sha256"]: r for r in rows if r["split"] == "test"}
    names = []
    for cat, cfg in plan["categories"].items():
        ids = cfg["test"]
        require([by_id[code]["image"] for code in ids] == original["test"][cat], "Test order changed")
        names.extend(ids)
    require(len(names) == len(set(names)) == len(by_id) == 1202, "Test coverage")
    require(sum(bool(row["mask"]) for row in by_id.values()) == 780, "Abnormal denominator changed")
    return by_id


def geometry(truth, shape):
    """Count native pixels and their object identities per 224-grid cell."""
    y, x = (axis(x) for x in shape)
    area = np.outer(np.bincount(y, minlength=SIDE), np.bincount(x, minlength=SIDE))
    require(area.sum() == np.prod(shape), "Unaccounted native pixels")
    if truth is None:
        return dict(area=area, native=0, regions=0, tiny=0)
    require(truth.shape == shape and truth.any(), "Empty or misregistered native label")
    img = truth.astype("uint8")
    other = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST).astype(bool)
    grid = np.asarray(Image.fromarray(img).resize((SIDE, SIDE), Image.Resampling.NEAREST)).astype(bool)
    num, labels = cv2.connectedComponents(img, connectivity=8)
    yy, xx = np.nonzero(truth)
    region = labels[yy, xx].astype(np.int64) - 1
    sizes = np.bincount(region, minlength=num-1)
    small = sizes * (SIDE**2) < 25 * img.size
    # Collapse repeated native pixels in the same (component, cell) pair.
    loc = region * (SIDE**2) + y[yy] * SIDE + x[xx]
    packed, counts = np.unique(loc, return_counts=True)
    reg, at = np.divmod(packed, SIDE**2)
    return dict(area=area, native=len(yy), regions=len(sizes), tiny=int(small.sum()),
                sizes=sizes, small=small, at=at, reg=reg, counts=counts, grid=grid, other=other,
                truth=truth, g1=int(grid.sum()), g2=int(other.sum()))


def load_geometry(archive, row):
    src = "C4kit/data/"
    with Image.open(BytesIO(checked(archive, src+row["image"], row["image_sha256"]))) as im:
        shape = (im.height, im.width)
    truth = None
    if row["mask"]:
        with Image.open(BytesIO(checked(archive, src+row["mask"], row["mask_sha256"]))) as im:
            truth = np.asarray(im.convert("L")) > 0
    return geometry(truth, shape)


def metrics(mask, geo):
    k = int(mask.sum())
    native = int(geo["area"][mask].sum()) if k else 0
    components = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)[0] - 1 if k else 0
    m = dict(k=k, marked=native, components=components)
    if not geo["native"]:
        return m
    loc = mask.ravel()[geo["at"]]
    by_reg = np.bincount(geo["reg"][loc], weights=geo["counts"][loc], minlength=geo["regions"])
    tp = int(by_reg.sum())
    covered = 2 * by_reg > geo["sizes"]
    m.update(region_bits="0x"+np.packbits(covered).tobytes().hex(),
             small_bits="0x"+np.packbits(geo["small"]).tobytes().hex(),
             dice=2 * tp / (geo["native"] + native), tp=tp, hit=int(tp > 0),
             covered=int(covered.sum()), tiny_covered=int((covered & geo["small"]).sum()))
    for j, field in enumerate(("grid", "other"), 1):
        same = int(np.count_nonzero(mask & geo[field]))
        union = geo[f"g{j}"] + k - same
        m[f"tp{j}"] = same
        m[f"iou{j}"] = same / union if union else 0.
    return m


def ap_for(scores, geo):
    order = np.argsort(scores.ravel())[::-1]
    weights = geo["area"].ravel()
    order = order[weights[order] > 0]
    ends = np.r_[np.diff(scores.ravel()[order]) != 0, True]
    positives = np.bincount(geo["at"], weights=geo["counts"], minlength=scores.size)
    tp = np.cumsum(positives[order])[ends]
    total = np.cumsum(weights[order])[ends]
    return float(np.sum(np.diff(tp, prepend=0) * tp / total) / geo["native"])


def exchange(before, after, geo):
    incoming, outgoing = after & ~before, before & ~after
    require(incoming.sum() == outgoing.sum(), "Changed the pixel budget")
    moved = [int(incoming.sum())]
    for mask in (incoming, outgoing):
        support = mask.ravel()[geo["at"]]
        hit = int(geo["counts"][support].sum())
        moved.extend([hit, int(geo["area"][mask].sum()) - hit])
    return moved


def score_pair(z, cat, cfg, draw, geos, kernel, writers):
    uid = unit_name(cat, draw)
    data = read_npz(z.read("units/" + uid + ".npz"))
    masks = check_masks(data, len(geos))
    times, table, mechanism, selection = writers
    maps = {}
    for bank in BANKS:
        rec = read_npz(z.read(f"banks/{uid}_{bank}.npz"))
        if bank in ("F", "FA"):
            maps[bank] = decode(rec, kernel)[:len(geos)]
        if bank == "F":
            peak = rec["thresholds"][0, 1]
            original = rec["chosen"]
            base = rec["raw"][:len(geos)].astype(np.float64)
        if bank == "FA":
            # FA shares F's row order. Only the last 39 training images are new.
            source = rec["chosen"]
            kept = np.isin(source, original)
            added = source >= FIT["F"] * PATCH**2
            require(not (kept & added).any(), "FA source overlap")
            expanded, old = rec["raw"].astype(np.float64), rec["old"].astype(np.float64)
            a = np.maximum(0., np.minimum(base,old)-expanded)
            b = np.maximum(0., base-old)
            c = np.maximum(0., expanded-base)
            np.testing.assert_allclose(base-a-b+c, expanded, rtol=1e-12, atol=1e-12)
            selection.writerow([cat, draw, kept.sum(), added.sum(), (~kept & ~added).sum(), a.size,
                                (a>0).sum(), (b>0).sum(), (c>0).sum()])
        times.writerow([cat, draw, bank] + [float(rec[f]) for f in ("feature_s", "build_s", "score_s", "peak_gib")]
                       + [float(data["output_s"]) if bank == "F" else 0.])
    for i, (code, g) in enumerate(zip(cfg["test"], geos, strict=True)):
        alarm = bool(masks["M"][i].any())
        info = dict(cat=cat, draw=draw, pos=i, image=code, gt=g["native"], regions=g["regions"],
                    tiny=g["tiny"], grid=g.get("g1", 0), alt=g.get("g2", 0), pixels=int(g["area"].sum()))
        for j, arm in enumerate(ARMS):
            m = masks[arm][i]
            values = metrics(m, g)
            if arm == "T":
                values["tight_fallback"] = int(alarm and not opened(maps["F"][i] > peak).any())
            if g["native"] and draw == 0 and arm in ("M", "D"):
                direct = native_outcome(m, g["truth"])
                require(direct == (values["dice"], bool(values["hit"]), values["marked"]), "Dice mismatch")
            if alarm and g["native"] and arm in ("M", "D"):
                s = maps["F" if arm == "M" else "FA"][i]
                values["ap"] = ap_for(s, g)
                if draw == 0:
                    require(abs(values["ap"]-native_ap(s, g["truth"])) < 1e-12, "AP mismatch")
            table.writerow(dict(**info, arm=arm, fallback=int(data["fallback"][j, i]), **values))
        if g["native"]:
            for other in ("M", "remove_gain"):
                mechanism.writerow([cat, draw, code, other, *exchange(masks[other][i], masks["D"][i], g)])
    return data


def evaluate(path, full, partial, dest):
    from contextlib import ExitStack
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(path))
        env = json.loads(z.read("summary.json"))["environment"]
        require(env["card"] == "A100", "This analysis expects the requested A100 run")
        origin = stack.enter_context(ZipFile(full))
        plan = json.loads(z.read("plan.json"))
        labels = manifest(plan, partial)
        kernel = np.load(BytesIO(z.read("basis.npy")), allow_pickle=False)
        dest.mkdir(parents=True, exist_ok=True)

        def writer(name, names, named=False):
            f = stack.enter_context((dest / name).open("w", encoding="utf8", newline=""))
            columns = names.split()
            if named:
                obj = csv.DictWriter(f, fieldnames=columns)
                obj.writeheader()
            else:
                obj = csv.writer(f)
                obj.writerow(columns)
            return obj

        table = writer("outcomes.csv", "cat draw pos image gt regions tiny grid alt pixels arm fallback "
                       "k marked components dice tp hit covered tiny_covered tp1 iou1 tp2 iou2 ap "
                       "region_bits small_bits tight_fallback", True)
        times = writer("offline.csv", "cat draw bank feature_s build_s score_s peak_gib output_s")
        trace = writer("online.csv", "cat pos called alarm peak_gib " + " ".join(TIMES))
        motion = writer("exchange.csv", "cat draw image before cells in_tp in_fp out_tp out_fp")
        selection = writer("prototypes.csv", "cat draw retained added reselected queries direct_gain old_gain increase")
        for cat, spec in plan["categories"].items():
            geos = [load_geometry(origin, labels[code]) for code in spec["test"]]
            n = sum(g["native"] > 0 for g in geos)
            print(f"{cat} · {n} 张缺陷图，{len(geos)-n} 张正常图，共 10 轮", flush=True)
            for draw in range(10):
                paired = score_pair(z, cat, spec, draw, geos, kernel, (times, table, motion, selection))
                if draw == 0:
                    for i, values in enumerate(paired["trace"]):
                        trace.writerow([cat, i, int(paired["trace_emitted"][i]),
                                        int(paired["masks"][0, i].any()), float(paired["online_peak_gib"]), *values])
            del geos
