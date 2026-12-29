# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator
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

CAT_ORDER = [
    "mvtec_ad/bottle",
    "mvtec_ad/capsule",
    "mvtec_ad/carpet",
    "mvtec_ad/screw",
    "visa/candle",
    "visa/capsules",
    "visa/cashew",
    "visa/pcb1",
    "all",
]


def format_cat(cat: str) -> str:
    name = str(cat).strip().split("/", 1)[-1]
    low = name.lower()
    if low == "pcb1":
        return "PCB1"
    if low == "all":
        return "All"
    return name[:1].upper() + name[1:]


def extract_gaps(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sf = (
        df["spatial_first"].astype(float)
        if "spatial_first" in df.columns
        else df["pooled"].astype(float) - df["sharp"].astype(float)
    )
    sl = (
        df["spatial_last"].astype(float)
        if "spatial_last" in df.columns
        else df["at_size"].astype(float) - df["consistent"].astype(float)
    )
    return sf.to_numpy(dtype=float), sl.to_numpy(dtype=float)


def ccdf_step(values: np.ndarray, y_floor: float) -> tuple[np.ndarray, np.ndarray]:
    vals = values[np.isfinite(values)]
    n = len(vals)
    pos = np.sort(vals[vals > 0.0])
    if n == 0 or len(pos) == 0:
        return np.array([0.0]), np.array([y_floor])
    uniq, counts = np.unique(pos, return_counts=True)
    xs = [0.0]
    ys = [100.0 * len(pos) / n]
    rem = len(pos)
    for u, c in zip(uniq, counts):
        xs.append(float(u))
        ys.append(100.0 * rem / n)
        rem -= int(c)
        xs.append(float(u))
        ys.append(100.0 * rem / n if rem > 0 else y_floor)
    return np.array(xs), np.array(ys)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "text.usetex": False,
        "axes.unicode_minus": False,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.labelsize": 8.5,
    })

    bounds = pd.read_csv(TAB / "shared_bounds.csv")
    bounds["cat"] = bounds["cat"].astype(str).str.strip()
    present = list(bounds["cat"])
    ordered = [c for c in CAT_ORDER if c in present] + [c for c in present if c not in CAT_ORDER]
    bounds = bounds.set_index("cat").loc[ordered].reset_index()
    sf_cat, sl_cat = extract_gaps(bounds)

    truth = pd.read_csv(TAB / "shared_truth.csv")
    sf_img, sl_img = extract_gaps(truth)
    valid = np.isfinite(sf_img) & np.isfinite(sl_img)
    sf_img, sl_img = sf_img[valid], sl_img[valid]
    n_img = len(sf_img)

    fig = plt.figure(figsize=(174.0 / 25.4, 94.0 / 25.4))
    ax_a = fig.add_axes([0.155, 0.145, 0.300, 0.670])
    ax_b = fig.add_axes([0.568, 0.145, 0.347, 0.670])

    # Panel a: per-category shared-support tightening
    groups = [c.split("/", 1)[0] if "/" in c else "all" for c in bounds["cat"]]
    ys, dividers, group_spans = [], [], {}
    cur = 0.0
    for i, grp in enumerate(groups):
        if i > 0 and grp != groups[i - 1]:
            dividers.append((cur - 0.3, grp == "all"))
            cur += 0.4
        ys.append(cur)
        group_spans.setdefault(grp, []).append(cur)
        cur += 1.0
    ys = np.array(ys)

    for y_div, is_all in dividers:
        ax_a.axhline(
            y_div,
            color=GRAY if is_all else LIGHT,
            lw=0.75 if is_all else 0.65,
            ls="--" if is_all else "-",
            alpha=0.65 if is_all else 0.85,
            zorder=0,
        )

    ax_a.axvline(0.0, color=LIGHT, lw=0.8, zorder=0)
    for y, sf_v, sl_v, cat in zip(ys, sf_cat, sl_cat, bounds["cat"]):
        is_all = cat.lower() == "all"
        lo, hi = min(sf_v, sl_v), max(sf_v, sl_v)
        if lo > 0.0:
            ax_a.plot([0.0, lo], [y, y], color=LIGHT, lw=0.85, zorder=1)
        ax_a.plot([lo, hi], [y, y], color=INK if is_all else GRAY, lw=1.85 if is_all else 1.4, zorder=2)
        ax_a.plot(
            sf_v, y, marker="o", color=BLUE, ms=5.8 if is_all else 5.0,
            markeredgecolor="white", markeredgewidth=0.6, linestyle="none", zorder=4,
        )
        ax_a.plot(
            sl_v, y, marker="D", color=RED, ms=5.2 if is_all else 4.5,
            markeredgecolor="white", markeredgewidth=0.6, linestyle="none", zorder=5,
        )

    x_max_a = float(max(np.max(sf_cat), np.max(sl_cat)))
    ax_a.set_xlim(-0.05 * x_max_a, x_max_a * 1.12)
    ax_a.set_ylim(ys[-1] + 0.75, ys[0] - 0.75)
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax_a.xaxis.grid(True, color=LIGHT, lw=0.6, alpha=0.65, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([format_cat(c) for c in bounds["cat"]], fontsize=8.0)
    for lbl, cat in zip(ax_a.get_yticklabels(), bounds["cat"]):
        if cat.lower() == "all":
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax_a.tick_params(axis="y", length=0, pad=4)
    ax_a.set_xlabel("Shared-support tightening (pp)", labelpad=5)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    y_trans = ax_a.get_yaxis_transform()
    for grp, g_lbl in (("mvtec_ad", "MVTec AD"), ("visa", "VisA")):
        if grp in group_spans:
            y0, y1 = min(group_spans[grp]) - 0.25, max(group_spans[grp]) + 0.25
            ax_a.plot([-0.30, -0.32, -0.32, -0.30], [y0, y0, y1, y1], transform=y_trans, color=LIGHT, lw=0.85, clip_on=False)
            ax_a.text(-0.39, 0.5 * (y0 + y1), g_lbl, transform=y_trans, rotation=90, va="center", ha="center", fontsize=8.0, color=GRAY, clip_on=False)

    # Panel b: empirical exceedance curves on log percentage / count axes
    y_floor = min(0.09, 70.0 / n_img)
    y_ceil = 120.0
    xs_sf, ys_sf = ccdf_step(sf_img, y_floor)
    xs_sl, ys_sl = ccdf_step(sl_img, y_floor)

    ax_b.plot(xs_sf, ys_sf, color=BLUE, lw=1.6, ls="-", zorder=3)
    ax_b.plot(xs_sl, ys_sl, color=RED, lw=1.6, ls=(0, (4.2, 2.0)), zorder=4)

    for thresh in (1.0, 5.0, 10.0):
        ms_o = 4.6 if thresh == 5.0 else 3.9
        ms_d = 4.2 if thresh == 5.0 else 3.5
        p_sf = 100.0 * float(np.mean(sf_img > thresh))
        p_sl = 100.0 * float(np.mean(sl_img > thresh))
        if p_sf > 0.0:
            ax_b.plot(thresh, p_sf, marker="o", color=BLUE, ms=ms_o, markeredgecolor="white", markeredgewidth=0.55, zorder=5)
        if p_sl > 0.0:
            ax_b.plot(thresh, p_sl, marker="D", color=RED, ms=ms_d, markeredgecolor="white", markeredgewidth=0.55, zorder=6)

    ax_b.axvline(5.0, color=GRAY, lw=0.85, ls=":", zorder=1)
    ax_b.text(4.72, 0.94, "5 pp", transform=ax_b.get_xaxis_transform(), ha="right", va="top", fontsize=8.0, color=GRAY)

    c5_sf = int(np.sum(sf_img > 5.0))
    c5_sl = int(np.sum(sl_img > 5.0))
    p5_sf = 100.0 * c5_sf / n_img
    p5_sl = 100.0 * c5_sl / n_img
    max_sf = float(np.max(sf_img))
    max_sl = float(np.max(sl_img))

    ax_b.text(0.975, 0.955, f"> 5 pp (n = {n_img})", transform=ax_b.transAxes, ha="right", va="top", fontsize=8.0, fontweight="bold", color=INK)
    ax_b.text(0.975, 0.870, f"Free   {c5_sf} ({p5_sf:.1f}%)", transform=ax_b.transAxes, ha="right", va="top", fontsize=8.0, color=BLUE)
    ax_b.text(0.975, 0.785, f"Known   {c5_sl} ({p5_sl:.1f}%)", transform=ax_b.transAxes, ha="right", va="top", fontsize=8.0, color=RED)

    x_upper_b = float(max(14.0, np.ceil(max(max_sf, max_sl) / 2.0) * 2.0))
    ax_b.set_xlim(-0.25, x_upper_b + 0.30)
    if x_upper_b <= 16.0:
        ax_b.set_xticks(np.arange(0.0, x_upper_b + 0.1, 2.0))
    else:
        ax_b.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))

    ax_b.set_yscale("log")
    ax_b.set_ylim(y_floor, y_ceil)
    ax_b.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.yaxis.grid(True, which="major", color=LIGHT, lw=0.6, alpha=0.65, zorder=0)
    ax_b.xaxis.grid(True, which="major", color=LIGHT, lw=0.5, alpha=0.45, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel("Tightening threshold (pp)", labelpad=5)
    ax_b.set_ylabel("Images exceeding threshold (%)", labelpad=5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_b_r = ax_b.twinx()
    ax_b_r.set_yscale("log")
    ax_b_r.set_ylim(y_floor * n_img / 100.0, y_ceil * n_img / 100.0)
    r_ticks = [t for t in (1, 10, 100) if t < n_img * 0.7] + [n_img]
    ax_b_r.set_yticks(r_ticks)
    ax_b_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax_b_r.yaxis.set_minor_locator(NullLocator())
    ax_b_r.spines["top"].set_visible(False)
    ax_b_r.spines["left"].set_visible(False)
    ax_b_r.spines["bottom"].set_visible(False)
    ax_b_r.spines["right"].set_color(GRAY)
    ax_b_r.spines["right"].set_linewidth(0.7)
    ax_b_r.tick_params(axis="y", colors=GRAY, labelsize=8.0, length=3.0, width=0.7)
    ax_b_r.set_ylabel("Image count", color=GRAY, fontsize=8.5, labelpad=5)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.6, ls="-", marker="o", ms=5.0, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.55, label=r"Free reference area ($B_{\mathrm{size}} - B_*$)"),
        Line2D([0], [0], color=RED, lw=1.6, ls=(0, (4.2, 2.0)), marker="D", ms=4.5, markerfacecolor=RED, markeredgecolor="white", markeredgewidth=0.55, label=r"Known reference area ($C(g) - H(g)$)"),
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.535, 0.945), ncol=2, frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.8, handletextpad=0.6)

    fig.text(0.018, 0.835, "a", fontsize=11.0, fontweight="bold", color=INK, ha="left", va="bottom")
    fig.text(0.490, 0.835, "b", fontsize=11.0, fontweight="bold", color=INK, ha="left", va="bottom")

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ed2.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
