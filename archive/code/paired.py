"""Frozen A100 array and mask decoding functions from the original paired.py.

Only the CPU readers and consistency checks used by optional extraction remain.
"""
from hashlib import sha256
import io
from pathlib import Path

import numpy as np

BANKS = ("F", "FA", "FB", "Fprime", "C")
FIT = dict(F=56, FA=95, FB=95, Fprime=56, C=36)
SIDE, PATCH = 224, 37
ARMS = ("M", "T", "B0", "C", "D", "Dt", "AB", "BA", "BB", "Fprime", "union",
        "C_at_M", "M_at_C", "remove_gain", "cut_ties")
DONOR = dict(D="M", Dt="T", AB="M", BA="B0", BB="B0", Fprime="M", union="M",
             C_at_M="M", M_at_C="C", remove_gain="M", cut_ties="M")
TIMES = ("encode_ms", "lookup_F_ms", "mask_M_ms", "mask_T_extra_ms", "lookup_FA_ms", "move_ms")


class Mismatch(RuntimeError):
    """A successfully read record violates the design. Do not silently rebuild it."""


def require(condition, message):
    if not condition:
        raise Mismatch(message)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(*arrays):
    h = sha256()
    for x in arrays:
        a = np.ascontiguousarray(x)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def unit_name(cat, r):
    return f"{cat.replace('/', '__')}_{r:02d}"


def prediction(raw, kernel):
    ix, weight = kernel[0].astype(int), kernel[1]
    out = np.empty((len(raw), SIDE, SIDE), dtype="<f4")
    for start in range(0, len(raw), 16):
        x = raw[start:start+16].astype(np.float64)
        for axis in (2, 1):
            shape = list(x.shape)
            shape[axis] = SIDE
            y = np.zeros(shape, np.float64)
            for i in range(ix.shape[1]):
                factor = weight[:, i] if axis == 2 else weight[:, i, None]
                y += np.take(x, ix[:, i], axis=axis) * factor
            x = y
        out[start:start+len(x)] = x
    return out


def decode(record, kernel):
    raw, delta = record["raw"], record["delta"]
    require(raw.dtype == np.float32 and raw.shape[1:] == (PATCH, PATCH) and
            np.isfinite(raw).all() and (raw >= 0).all(), "原始查询距离失配")
    require(delta.dtype in (np.int8, np.int16, np.int32) and
            delta.shape == (len(raw), SIDE, SIDE), "残差格式错误")
    pred = prediction(raw, kernel)
    pred.view("<i4")[:] += delta
    require(array_hash(pred) == record["maps_sha"].item(), "分数图没有逐位还原")
    return pred


def read_npz(path_or_bytes):
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with np.load(src, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def unpack_masks(bits):
    require(bits.dtype == np.uint8 and bits.shape[1:] == (SIDE * SIDE // 8,), "掩膜编码错误")
    return np.unpackbits(bits, axis=1).reshape(-1, SIDE, SIDE).astype(bool)


def get_masks(unit):
    require(unit["arms"].tolist() == list(ARMS), "输出分组顺序变化")
    return {arm: unpack_masks(bits) for arm, bits in zip(ARMS, unit["masks"], strict=True)}


def check_masks(unit, n):
    masks = get_masks(unit)
    require(unit["masks"].shape == (len(ARMS), n, SIDE * SIDE // 8)
            and unit["fallback"].shape == (len(ARMS), n) and unit["fallback"].dtype == bool,
            "掩膜数或回退数失配")
    areas = {name: x.sum(axis=(1, 2)) for name, x in masks.items()}
    for key in ("M", "T", "B0", "C", "cut_ties"):
        require(not unit["fallback"][ARMS.index(key)].any(), key + " 回退标记错误")
    equal = areas["M"] == areas["B0"]
    for a, b in (("M", "B0"), ("D", "BA"), ("AB", "BB")):
        require(np.array_equal(masks[a][equal], masks[b][equal]), "同面积交叉读出不一致")
    require(not (masks["T"] & ~masks["M"]).any() and
            np.array_equal(areas["M"] > 0, areas["T"] > 0), "收紧阈值后报警改变")
    for arm, donor in DONOR.items():
        require(np.array_equal(areas[arm], areas[donor]), arm + " 不等面积")
        fallback = unit["fallback"][ARMS.index(arm)]
        require(not (fallback & (areas[donor] == 0)).any() and
                np.array_equal(masks[arm][fallback], masks[donor][fallback]), arm + " 回退失配")
    return masks
