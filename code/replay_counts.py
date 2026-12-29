"""Frozen CPU-only helpers for optional G4 and L4 count extraction.

These are unchanged function bodies from the original replay audit. Only
the imports and constants needed by extract_sensitivity.py are bundled.
"""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

SIDE = 224
AREA = 25
cv2.setNumThreads(1)


# area.py
@lru_cache(maxsize=16)
def axis(n):
    src = np.arange(SIDE, dtype=np.int32)[None]
    return np.asarray(Image.fromarray(src).resize((n, 1), Image.Resampling.NEAREST))[0]


def references(truth):
    """Original working grid, native-contact support, alternate grid."""
    b = truth.astype(np.uint8)
    grid = np.asarray(Image.fromarray(b).resize((SIDE, SIDE), Image.Resampling.NEAREST)) > 0
    other = cv2.resize(b, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST) > 0
    y, x = np.nonzero(truth)
    native = np.zeros_like(grid)
    native[axis(b.shape[0])[y], axis(b.shape[1])[x]] = True
    return grid, native, other


def opened(binary):
    n, lab = cv2.connectedComponents(np.ascontiguousarray(binary, dtype=np.uint8), connectivity=8)
    keep = np.bincount(lab.ravel(), minlength=n) >= AREA
    keep[0] = False
    return keep[lab]


def prefix(scores, k):
    """Return fixed and boundary sets and number taken at that boundary.

    The retained super-level sets are nested. Search the actual float32 levels
    for the highest one still retaining k pixels. No rounding or jitter.
    """
    if k < 0 or k > scores.size or scores.size < AREA or not np.isfinite(scores).all():
        raise ValueError("Invalid area or score map")
    if k == 0:
        empty = np.zeros_like(scores, bool)
        return empty, empty, 0
    levels = np.unique(scores)
    left, right = 0, len(levels)
    while right - left > 1:
        mid = (left + right) // 2
        if opened(scores >= levels[mid]).sum() >= k:
            left = mid
        else:
            right = mid
    fixed = opened(scores > levels[left])
    included = opened(scores >= levels[left])
    q = k - int(fixed.sum())
    boundary = included & ~fixed
    assert (not (fixed & ~included).any()) and 0 < q <= boundary.sum()
    return fixed, boundary, q


def take(fixed, boundary, q):
    pred = fixed.copy(order="C")
    pred.ravel()[np.flatnonzero(boundary)[:q]] = True
    return pred


def tie_bounds(fixed, boundary, q, grid, native):
    """Joint bounds for contact and IoU >= .5 with native contact.

    A required native pixel can consume one place that could otherwise be
    a grid TP. Optimize the joint event, not the two marginal possibilities.
    """
    k = int(fixed.sum()) + q
    n = int(boundary.sum())
    t = int((fixed & grid).sum())
    g = int(grid.sum())
    p = int((boundary & grid).sum())
    mn, mx = t + max(0, q - (n - p)), t + min(q, p)
    supported = int((boundary & native).sum())
    prehit = bool((fixed & native).any())
    certain = prehit or q > n - supported
    possible = prehit or (q > 0 and supported > 0)
    joint_max = mx
    if not prehit and possible:
        both = int((boundary & native & grid).any())
        joint_max = t + both + min(q - 1, p - both)
    return dict(tp_min=mn, tp_max=mx, contact_min=int(certain and mn > 0),
                contact_max=int(possible and joint_max > 0),
                high_min=int(certain and mn > 0 and 3 * mn >= g + k),
                high_max=int(possible and joint_max > 0 and 3 * joint_max >= g + k))




# verify.py
def mask_getter(original, full):
    tsv = original.read("source/p6_files.tsv")
    entries = {r["image"]: r for r in csv.DictReader(io.StringIO(tsv.decode()), delimiter="\t")}
    cache = {}

    def get(test_id):
        if test_id not in cache:
            entry = entries[test_id]
            data = full.read("C4kit/data/" + entry["mask"])
            assert hashlib.sha256(data).hexdigest() == entry["mask_sha256"]
            with Image.open(io.BytesIO(data)) as im:
                cache[test_id] = references(np.asarray(im.convert("L")) > 0)
        return cache[test_id]
    return get




# audit_l4.py
def high(pred, refs):
    grid, native, _ = refs
    tp = int((pred & grid).sum())
    return int(tp > 0 and 3 * tp >= grid.sum() + pred.sum() and (pred & native).any())


def thresholds(scores, refs, cal, weight, changes, ranks):
    """All common order statistics and each possible cutoff with <=4 alarms."""
    ranks += weight * np.array([high(opened(scores > cut), refs) for cut in cal])
    # Just below each distinct score, the entire tied level enters the mask.
    # The original rule is strict, so including v costs count(cal >= v).
    previous = 0
    for v in np.unique(scores[scores > cal[4]])[::-1]:
        current = high(opened(scores >= v), refs)
        if current != previous:
            changes[v] += weight * (current - previous)
            previous = current


def other_labels(row, scores, own, others):
    """Hold map and area fixed. Allow the most favourable incorrect annotation."""
    fixed, boundary, q = prefix(scores, row["k"])
    pred = take(fixed, boundary, q)
    assert high(pred, own) == row["high"]
    matches = [tie_bounds(fixed, boundary, q, g, native)["high_max"]
               for g, native, _ in others]
    assert matches
    return Counter(maps=1, true=row["high_min"], any_wrong=int(any(matches)),
                   pairs=len(matches), only_true=row["high_min"] * int(not any(matches)))




# audit_scope.py
def limits(tp, fp, native, grid_truth, target_size, same_map):
    """Conservative containment bounds for a prefix of a fixed pixel ordering.

    The saved masks at different thresholds on one map must be nested.
    A prefix of length k has at least t - (a - k)+ and at most t + (k - a)+
    true positives, for every archived prefix of size a containing t true ones.
    Native contact is also monotone under the fixed nearest-neighbour lift.
    """
    t, f, h = tp[same_map], fp[same_map], native[same_map]
    a = t + f
    for i in range(len(a)):
        for j in range(len(a)):
            smaller = a[i] <= a[j]
            if np.any(smaller & ((t[i] > t[j]) | (f[i] > f[j]) | (h[i] > h[j]))):
                raise ValueError("Non-nested counts under one score map.")
    k = target_size
    lower = np.maximum(np.maximum(0, k - (224**2 - grid_truth)), (t - np.maximum(0, a - k)).max(axis=0))
    upper = np.minimum(np.minimum(grid_truth, k), (t + np.maximum(0, k - a)).min(axis=0))
    forced_hit = (h & (a <= k)).any(axis=0)
    forced_miss = (~h & (a >= k)).any(axis=0)
    if np.any(lower > upper) or (forced_hit & forced_miss).any():
        raise ValueError("Contradictory prefix bounds.")
    return (
        (lower > 0) & forced_hit,
        (upper > 0) & ~forced_miss,
        (3 * lower >= grid_truth + k) & forced_hit & (lower > 0),
        (3 * upper >= grid_truth + k) & ~forced_miss & (upper > 0),
    )


def audit(archive, output, cases=None):
    totals = defaultdict(Counter)
    positions = defaultdict(set)
    queue = defaultdict(lambda: defaultdict(set))
    units = set()
    times = Counter()
    held_out = 0
    unique_pairs = Counter()
    per_category = Counter()
    with ZipFile(archive) as z:
        plan = json.loads(z.read("p6/plan.json"))
        index = {tuple(key): i for i, key in enumerate(plan["arm_keys"])}
        for line in csv.DictReader(io.StringIO(z.read("p6/c4_timing.csv").decode("utf-8-sig"))):
            times[line["bb"]] += float(line["extraction_s"]) + float(line["seconds"])
        for name in sorted(z.namelist()):
            if not name.startswith("p6/rounds/") or not name.endswith(".npz"):
                continue
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as a:
                meta = json.loads(a["meta"].item())
                t, f = (a[k].astype(np.int64) for k in ("tp", "fp"))
                h, score, tau = a["hit"].astype(bool), a["score"], a["threshold"]
                g = np.array(meta["gt"], dtype=np.int64)
                assert np.all(t + a["fn"] == g)
            cat, bb, r = meta["cat"], meta["bb"], meta["r"]
            key = (cat, bb, r)
            assert key not in units
            units.add(key)
            assert meta["ids"] == plan["test"][cat]
            assert meta["order"] == plan["samples"][cat][r]["order"]
            banks = meta["banks"]
            for bank in "GB":
                o, m, c = (index[bank, x, "cc"] for x in ("O2", "Cal", "Cal2"))
                assert np.array_equal(score[o], score[c])
                good = h & (t > 0) & (2 * t >= g + f)
                for direction, i, j, fit, pair in [
                    ("M_to_C", m, c, 36, ("O2", "Cal2")),
                    ("C_to_M", c, m, 56, ("O", "Cal")),
                ]:
                    k = t[i] + f[i]
                    lost = good[i] & ~h[j] & (t[j] == 0)
                    panels = [index[bank, arm, rule] for arm in pair for rule in ("cc", "filtered")]
                    assert np.all(score[panels] == score[j])
                    # Leave out each known cutoff and check it against the
                    # interval built from the other three. No map is replayed.
                    for p in panels:
                        keep = [cut for cut in panels if cut != p]
                        low, high, qlow, qhigh = limits(t, f, h, g, t[p] + f[p], keep)
                        contact = h[p] & (t[p] > 0)
                        assert not ((low & ~contact) | (contact & ~high)).any()
                        assert not ((qlow & ~good[p]) | (good[p] & ~qhigh)).any()
                        held_out += len(g)
                    lh, uh, lq, uq = limits(t, f, h, g, k, panels)
                    assert not np.any(lh & ~uh) and not np.any(lq & ~uq)
                    s = totals[direction]
                    silent = (t[j] + f[j]) == 0
                    below = score[j] <= tau[j]
                    assert not np.any(below & ~silent)
                    old_blank = (t[o] + f[o]) == 0
                    for tag, v in {
                        "lost": lost,
                        "below": below,
                        "area_filter": silent & ~below,
                        "off_target": ~silent,
                        "contact_lower": lh,
                        "contact_upper": uh,
                        "half_lower": lq,
                        "half_upper": uq,
                        "initial_blank": old_blank,
                        "initial_off": ~h[o] & ~old_blank,
                        "initial_high": good[o],
                        "initial_partial": h[o] & ~good[o],
                    }.items():
                        s[tag] += int((v & lost).sum())
                    s["initial_high_denominator"] += int(good[i].sum())
                    positions[direction].update((cat, int(n)) for n in np.flatnonzero(lost))
                    if direction == "M_to_C":
                        per_category[cat] += int(lost.sum())
                        both_shared = all(
                            banks["G" + z]["chosen"] == banks["B" + z]["chosen"] for z in ("36", "56")
                        )
                        if bank == "G" or not both_shared:
                            unique_pairs.update(
                                below=int((lost & below).sum()),
                                filtered=int((lost & silent & ~below).sum()),
                                away=int((lost & ~silent).sum()),
                            )
                    # Within a category, backbone, draw and fit size, equal ordered
                    # bank indices use the same features. Keep both estimands but
                    # schedule only one score map for each affected test position.
                    current = banks[bank + str(fit)]["chosen"]
                    assert len(current) == len(set(current)) == 4096
                    shared = current == banks["G" + str(fit)]["chosen"]
                    source = "G" if shared else "B"
                    if shared and bank == "B":
                        for arm in pair:
                            lft, rgt = [index[zbank, arm, "cc"] for zbank in "GB"]
                            assert all(np.array_equal(x[lft], x[rgt]) for x in (score, t, f, h, tau))
                    if cases is not None and direction == "M_to_C":
                        for n in np.flatnonzero(lost):
                            stage = ("known" if lq[n] or not uq[n] else
                                     "A" if old_blank[n] else "B")
                            cases.append(dict(
                                stage=stage, cat=cat, bb=bb, draw=r, bank=bank, source=source,
                                position=int(n), k=int(k[n]), g=int(g[n]), m_tp=int(t[i,n]),
                                loss="below" if below[n] else "filtered" if silent[n] else "off",
                                old_blank=int(old_blank[n]), old_contact=int(h[o,n] and t[o,n]>0),
                                old_high=int(good[o,n]), threshold_change=int(np.sign(tau[c] - tau[o])),
                                duplicate=int(bank == "B" and both_shared),
                                contact_min=int(lh[n]), contact_max=int(uh[n]),
                                high_min=int(lq[n]), high_max=int(uq[n]),
                            ))
                    for n in np.flatnonzero(lost & uq & ~lq):
                        stage = (
                            "A"
                            if direction == "M_to_C" and old_blank[n]
                            else ("B" if direction == "M_to_C" else "R")
                        )
                        positions[stage].add((cat, int(n)))
                        queue[(stage, cat, bb, r, fit, source)][bank].add(int(n))
    assert len(units) == 160 and len(index) == 30
    print("Archived cutoff checks", held_out, "violations 0")
    print("M_to_C by category", dict(sorted(per_category.items())))
    print("M_to_C after merging identical bank pairs", dict(unique_pairs))
    rows = []
    for key, requests in sorted(queue.items()):
        stage, cat, bb, r, fit, source = key
        maps = set().union(*requests.values())
        rows.append(
            dict(
                stage=stage,
                category=cat,
                backbone=bb,
                draw=r,
                fit=fit,
                source_bank=source,
                G_observations=len(requests["G"]),
                B_observations=len(requests["B"]),
                unique_maps=len(maps),
            )
        )
    for stage in "ABR":
        selected = [a for a in rows if a["stage"] == stage]
        groups = {(a["category"], a["backbone"], a["draw"]) for a in selected}
        logical = sum((a["G_observations"] > 0) + (a["B_observations"] > 0) for a in selected)
        n = sum(a["unique_maps"] for a in selected)
        obs = sum(a["G_observations"] + a["B_observations"] for a in selected)
        print(
            f"{stage} | obs {obs}, images {len(positions[stage])}, draws by category and backbone "
            f"{len(groups)}, banks {logical}, distinct banks {len(selected)}, maps {n}, "
            f"float32 {n * 224**2 * 4 / 2**20:.2f} MiB"
        )
    for side, s in totals.items():
        print(side, "images", len(positions[side]), dict(s))
        assert s["lost"] == s["below"] + s["area_filter"] + s["off_target"]
        assert s["lost"] == sum(s["initial_" + x] for x in ("blank", "off", "high", "partial"))
    print("Prior extraction plus compute in seconds", {k: round(x, 2) for k, x in times.items()})
    if output:
        with output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
