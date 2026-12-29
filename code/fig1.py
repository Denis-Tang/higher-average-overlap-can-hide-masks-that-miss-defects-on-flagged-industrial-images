# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "output/tables"
FIG = ROOT / "figures"
DATA = ROOT / "data"

INK = "#192F42"
BLUE = "#216782"
RED = "#BB4D31"
TEAL = "#087A70"
GRAY = "#586879"
LIGHT = "#C4CFD6"
BG = "#F4F6F8"

W_MM, H_MM = 174.0, 132.0
SCALE_C = 0.5


def rect_mm(x: float, y: float, w: float, h: float) -> list[float]:
    return [x / W_MM, y / H_MM, w / W_MM, h / H_MM]


def crop_window(union: np.ndarray) -> tuple[slice, slice]:
    h, w = union.shape
    if not np.any(union):
        return slice(0, h), slice(0, w)
    ys, xs = np.nonzero(union)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    span = max(y1 - y0 + 1, x1 - x0 + 1)
    pad = max(12, int(round(0.22 * span)))
    side = min(h, w, max(48, span + 2 * pad))
    top = int(round(0.5 * (y0 + y1) - 0.5 * (side - 1)))
    left = int(round(0.5 * (x0 + x1) - 0.5 * (side - 1)))
    top = max(0, min(h - side, max(min(top, y0), y1 - side + 1)))
    left = max(0, min(w - side, max(min(left, x0), x1 - side + 1)))
    return slice(top, top + side), slice(left, left + side)


def mask_rgb(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    img = np.empty((*gt.shape, 3), dtype=float)
    img[:] = to_rgb(BG)
    img[gt & ~pred] = to_rgb(LIGHT)
    img[pred & ~gt] = to_rgb(RED)
    img[pred & gt] = to_rgb(TEAL)
    return img


def draw_gt_contour(ax: plt.Axes, gt: np.ndarray) -> None:
    if np.any(gt) and not np.all(gt):
        arr = gt.astype(float)
        ax.contour(arr, levels=[0.5], colors=["#FFFFFF"], linewidths=1.6, zorder=3)
        ax.contour(arr, levels=[0.5], colors=[INK], linewidths=0.95, zorder=4)


def weighted_ecdf(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(values, kind="mergesort")
    ux, inv = np.unique(values[order], return_inverse=True)
    uw = np.bincount(inv, weights=weights[order])
    cdf = np.cumsum(uw)
    cdf[-1] = 1.0
    x_plot = np.concatenate(([ux[0]], ux))
    y_plot = np.concatenate(([0.0], cdf * 100.0))
    med = float(ux[min(int(np.searchsorted(cdf, 0.5, side="left")), len(ux) - 1)])
    return x_plot, y_plot, med


def weighted_exceedance(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(values, kind="mergesort")
    ux, inv = np.unique(values[order], return_inverse=True)
    uw = np.bincount(inv, weights=weights[order])
    exc = np.clip((1.0 - np.cumsum(uw)) * 100.0, 0.0, 100.0)
    exc[-1] = 0.0
    if ux[0] > 0.0:
        x_plot = np.concatenate(([0.0], ux))
        y_plot = np.concatenate(([100.0], exc))
    else:
        x_plot, y_plot = ux, exc
    return x_plot, y_plot, float(np.sum(values * weights))


def log_ticks(max_val: float) -> list[int]:
    if max_val <= 30:
        cands = [1, 2, 5, 10, 20, 30]
    elif max_val <= 250:
        cands = [1, 2, 5, 10, 20, 50, 100, 200]
    elif max_val <= 2500:
        cands = [1, 3, 10, 30, 100, 300, 1000, 3000]
    else:
        cands = [10**p for p in range(0, int(np.ceil(np.log10(max_val))) + 1)]
    ticks = [t for t in cands if t <= max_val * 1.12]
    if not ticks:
        ticks = [1]
    if ticks[-1] < max_val and max_val / ticks[-1] > 1.8:
        nxt = [t for t in cands if t > max_val]
        if nxt:
            ticks.append(nxt[0])
    return ticks


def fwd_log1p(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return np.where(a >= 0.0, np.log1p(np.maximum(a, 0.0) / SCALE_C), a / SCALE_C)


def inv_log1p(y: np.ndarray) -> np.ndarray:
    a = np.asarray(y, dtype=float)
    return np.where(a >= 0.0, SCALE_C * np.expm1(np.maximum(a, 0.0)), SCALE_C * a)


def main() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.usetex": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.edgecolor": GRAY,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
        }
    )

    with np.load(DATA / "example.npz", allow_pickle=False) as ex:
        field = np.asarray(ex["field"], dtype=float)
        strict = np.asarray(ex["strict"]) > 0
        loose = np.asarray(ex["loose"]) > 0
        gt = np.asarray(ex["gt"]) > 0
        dice_strict = float(np.asarray(ex["dice_strict"]).item()) * 100.0
        dice_loose = float(np.asarray(ex["dice_loose"]).item()) * 100.0
        tau_strict = float(np.asarray(ex["tau_strict"]).item())
        tau_loose = float(np.asarray(ex["tau_loose"]).item())

    k_gt = int(gt.sum())
    k_strict = int(strict.sum())
    k_loose = int(loose.sum())
    r_sl, c_sl = crop_window(strict | loose | gt)
    field_c, strict_c, loose_c, gt_c = field[r_sl, c_sl], strict[r_sl, c_sl], loose[r_sl, c_sl], gt[r_sl, c_sl]

    df = pd.read_csv(TAB / "agreement.csv")
    w = df["weight"].to_numpy(dtype=float)
    w = w / np.sum(w)
    ratio = df["ratio"].to_numpy(dtype=float)
    cal_pp = df["cal_pp"].to_numpy(dtype=float)
    at_a_pp = df["at_A_pp"].to_numpy(dtype=float)
    at_b_pp = df["at_B_pp"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    score_cmap = LinearSegmentedColormap.from_list(
        "score_blue", ["#F7F9FB", "#CFE0E8", "#74A5BA", BLUE, INK]
    )

    top_xs = [15.0, 70.0, 125.0]
    img_y, img_s = 74.5, 46.0
    axes_top = [fig.add_axes(rect_mm(x, img_y, img_s, img_s)) for x in top_xs]

    finite = field_c[np.isfinite(field_c)]
    vmin, vmax = np.percentile(finite, [2.0, 99.5]) if finite.size else (0.0, 1.0)
    if vmax <= vmin:
        vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1.0

    im = axes_top[0].imshow(
        field_c, cmap=score_cmap, vmin=vmin, vmax=vmax, interpolation="nearest", origin="upper", aspect="equal"
    )
    draw_gt_contour(axes_top[0], gt_c)

    axes_top[1].imshow(mask_rgb(strict_c, gt_c), interpolation="nearest", origin="upper", aspect="equal")
    draw_gt_contour(axes_top[1], gt_c)

    axes_top[2].imshow(mask_rgb(loose_c, gt_c), interpolation="nearest", origin="upper", aspect="equal")
    draw_gt_contour(axes_top[2], gt_c)

    headers = [
        ("a", "Fixed score map", f"GT area = {k_gt} cells"),
        ("b", f"Strict (\u03c4 = {tau_strict:.2f})", f"k = {k_strict}, Dice = {dice_strict:.1f}%"),
        ("c", f"Loose (\u03c4 = {tau_loose:.2f})", f"k = {k_loose}, Dice = {dice_loose:.1f}%"),
    ]
    for ax, x0, (lbl, title, sub) in zip(axes_top, top_xs, headers):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(GRAY)
            sp.set_linewidth(0.75)
        cx = (x0 + 0.5 * img_s) / W_MM
        fig.text(cx, 126.2 / H_MM, title, ha="center", va="bottom", fontsize=8.5, color=INK)
        fig.text(cx, 122.2 / H_MM, sub, ha="center", va="bottom", fontsize=8.0, color=GRAY)
        fig.text((x0 - 4.5) / W_MM, 125.6 / H_MM, lbl, ha="left", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    cax = fig.add_axes(rect_mm(15.0, 70.3, img_s, 2.2))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(GRAY)
    cb.outline.set_linewidth(0.65)
    cb.locator = MaxNLocator(nbins=4)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=8.0, length=2.4, pad=2.0, width=0.65, colors=INK)
    fig.text(13.4 / W_MM, 71.4 / H_MM, "Score", ha="right", va="center", fontsize=8.0, color=GRAY)

    mask_handles = [
        Line2D([0], [0], color=INK, lw=1.1, label="GT boundary"),
        Patch(facecolor=TEAL, edgecolor="none", label="Overlap"),
        Patch(facecolor=RED, edgecolor="none", label="Pred. only"),
        Patch(facecolor=LIGHT, edgecolor=GRAY, lw=0.45, label="Missed GT"),
    ]
    fig.legend(
        handles=mask_handles,
        loc="center",
        bbox_to_anchor=(120.5 / W_MM, 71.3 / H_MM),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        handlelength=1.35,
        handletextpad=0.45,
        columnspacing=1.05,
    )

    ax_d = fig.add_axes(rect_mm(15.0, 12.0, 69.0, 41.0))
    ax_e = fig.add_axes(rect_mm(102.0, 12.0, 69.0, 41.0))
    fig.text(10.5 / W_MM, 54.5 / H_MM, "d", ha="left", va="bottom", fontsize=11.0, fontweight="bold", color=INK)
    fig.text(97.5 / W_MM, 54.5 / H_MM, "e", ha="left", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    xr, yr, med_r = weighted_ecdf(ratio, w)
    max_r = float(xr[-1])
    rticks = log_ticks(max_r)
    xmin_d = 0.92
    xmax_d = max(max_r * 1.18, rticks[-1] * 1.06)

    ax_d.plot(xr, yr, color=BLUE, lw=1.8, drawstyle="steps-post", zorder=3)
    ax_d.plot([xmin_d, med_r], [50.0, 50.0], color=GRAY, ls="--", lw=0.9, zorder=2)
    ax_d.plot([med_r, med_r], [-2.5, 50.0], color=GRAY, ls="--", lw=0.9, zorder=2)
    ax_d.plot([med_r], [50.0], marker="o", ms=4.2, mfc="#FFFFFF", mec=BLUE, mew=1.2, zorder=5)

    med_frac = (np.log10(med_r) - np.log10(xmin_d)) / (np.log10(xmax_d) - np.log10(xmin_d))
    if med_frac <= 0.62:
        ax_d.annotate(
            f"Median = {med_r:.2f}\u00d7",
            xy=(med_r, 24.0),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.0,
            color=INK,
        )
    else:
        ax_d.annotate(
            f"Median = {med_r:.2f}\u00d7",
            xy=(med_r, 24.0),
            xytext=(-5, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.0,
            color=INK,
        )

    ax_d.set_xscale("log")
    ax_d.set_xlim(xmin_d, xmax_d)
    ax_d.set_ylim(-2.5, 103.5)
    ax_d.xaxis.set_major_locator(FixedLocator(rticks))
    ax_d.xaxis.set_major_formatter(FixedFormatter([str(t) for t in rticks]))
    ax_d.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax_d.xaxis.set_minor_formatter(NullFormatter())
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Mask area ratio (large k / small k)", labelpad=3.5)
    ax_d.set_ylabel("Weighted ECDF (%)", labelpad=3.5)

    x_cal, y_cal, m_cal = weighted_exceedance(cal_pp, w)
    x_a, y_a, m_a = weighted_exceedance(at_a_pp, w)
    x_b, y_b, m_b = weighted_exceedance(at_b_pp, w)

    ax_e.plot(
        x_a, y_a, color=TEAL, lw=1.6, dashes=(4.5, 2.2), drawstyle="steps-post",
        label=f"Fixed area A (mean {m_a:.2f})", zorder=3,
    )
    ax_e.plot(
        x_b, y_b, color=INK, lw=1.6, dashes=(1.3, 1.8), drawstyle="steps-post",
        label=f"Fixed area B (mean {m_b:.2f})", zorder=4,
    )
    ax_e.plot(
        x_cal, y_cal, color=RED, lw=1.9, ls="-", drawstyle="steps-post",
        label=f"Cal. split (mean {m_cal:.2f})", zorder=5,
    )
    ax_e.plot([0.0], [y_a[0]], marker="s", ms=3.2, color=TEAL, zorder=6)
    ax_e.plot([0.0], [y_b[0]], marker="^", ms=3.5, color=INK, zorder=6)
    ax_e.plot([0.0], [y_cal[0]], marker="o", ms=3.4, color=RED, zorder=7)

    max_pp = float(max(cal_pp.max(), at_a_pp.max(), at_b_pp.max()))
    ax_e.set_xscale("function", functions=(fwd_log1p, inv_log1p))
    eticks = [0, 0.5, 1, 2, 5, 10, 20, 50, 100]
    ax_e.set_xlim(-0.04, max(100.0, max_pp) * 1.06)
    ax_e.set_ylim(-2.5, 103.5)
    ax_e.xaxis.set_major_locator(FixedLocator(eticks))
    ax_e.xaxis.set_major_formatter(FixedFormatter(["0", "0.5", "1", "2", "5", "10", "20", "50", "100"]))
    ax_e.xaxis.set_minor_locator(FixedLocator([]))
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Absolute Dice change, |\u0394Dice| (Dice points)", labelpad=3.5)
    ax_e.set_ylabel("Exceedance probability (%)", labelpad=3.5)

    handles_e, labels_e = ax_e.get_legend_handles_labels()
    order_leg = [2, 0, 1]
    ax_e.legend(
        [handles_e[i] for i in order_leg],
        [labels_e[i] for i in order_leg],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        fontsize=8.0,
        handlelength=1.8,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.25,
    )

    for ax in (ax_d, ax_e):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, color=LIGHT, lw=0.5, alpha=0.7, zorder=0)
        ax.set_axisbelow(True)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig1.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
