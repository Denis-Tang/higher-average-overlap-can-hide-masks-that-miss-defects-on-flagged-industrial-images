# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "output/tables"
FIG = ROOT / "figures"
DATA = ROOT / "data"

INK = "#192F42"
BLUE = "#216782"
BLUE_LT = "#D5E5EC"
RED = "#BB4D31"
RED_LT = "#F2DDD7"
TEAL = "#087A70"
GRAY = "#586879"
GRAY_LT = "#E3E8EC"
LINE = "#C4CFD6"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "text.usetex": False,
        "axes.unicode_minus": True,
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.5,
    }
)


def main() -> None:
    iv = pd.read_csv(TAB / "intervals.csv")
    cr = pd.read_csv(TAB / "crossed.csv")

    fig = plt.figure(figsize=(174.0 / 25.4, 136.0 / 25.4))

    ax_a = fig.add_axes([0.172, 0.585, 0.333, 0.340])
    ax_b = fig.add_axes([0.618, 0.585, 0.357, 0.340])
    ax_c = fig.add_axes([0.172, 0.095, 0.358, 0.335])

    # Panel a: primary vs control contrasts
    a_spec = [
        ("D-M", "D − M"),
        ("BB-B0", "BB − B0"),
        ("Dt-T", r"D$_t$ − T"),
        ("Fprime-M", "F′ − M"),
        ("union-M", "Union − M"),
        ("cut_ties-M", "Row ties − M"),
        ("T-M", "T − M"),
    ]
    iv_a = iv.set_index("contrast").loc[[k for k, _ in a_spec]].reset_index()
    y_a = np.array([0.0, 1.35, 2.35, 3.35, 4.35, 5.35, 6.35])

    ax_a.grid(axis="x", color=LINE, lw=0.5, alpha=0.65, zorder=0)
    ax_a.axvline(0.0, color=GRAY, lw=0.9, ls="--", zorder=1)
    ax_a.axhline(0.675, color=LINE, lw=0.75, zorder=1)

    for i, row in iv_a.iterrows():
        pp, lo, hi = float(row["pp"]), float(row["lo"]), float(row["hi"])
        xerr = np.array([[max(0.0, pp - lo)], [max(0.0, hi - pp)]])
        is_pri = i == 0
        col = INK if is_pri else GRAY
        ax_a.errorbar(
            pp,
            y_a[i],
            xerr=xerr,
            fmt="none",
            ecolor=col,
            elinewidth=1.85 if is_pri else 1.25,
            capsize=2.1 if is_pri else 1.7,
            capthick=1.15 if is_pri else 0.85,
            zorder=3,
        )
        ax_a.plot(
            pp,
            y_a[i],
            marker="D" if is_pri else "o",
            ms=5.5 if is_pri else 4.5,
            color=col,
            mec="white",
            mew=0.55,
            ls="none",
            zorder=4,
        )

    lo_min = float(iv_a["lo"].min())
    hi_max = float(iv_a["hi"].max())
    span_a = max(hi_max - lo_min, 0.1)
    ax_a.set_xlim(min(0.0, lo_min) - 0.10 * span_a, max(0.0, hi_max) + 0.10 * span_a)
    ax_a.set_ylim(y_a[-1] + 0.65, -0.65)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl in a_spec])
    ax_a.get_yticklabels()[0].set_fontweight("bold")
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax_a.set_xlabel("Native Dice difference (pp)", labelpad=4)
    ax_a.legend(
        handles=[
            Line2D([0], [0], color=INK, lw=1.8, marker="D", ms=5.0, mec="white", mew=0.5, label="Primary"),
            Line2D([0], [0], color=GRAY, lw=1.25, marker="o", ms=4.4, mec="white", mew=0.5, label="Controls"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    # Panel b: category-wise budget vs ranking swap
    b_names = [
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
    mask_b = (cr["cohort"] == "both") & (
        ((cr["scope"] == "cat") & (cr["name"] != "all"))
        | ((cr["scope"] == "all") & (cr["name"] == "all"))
    )
    cr_b = cr.loc[mask_b].set_index("name").loc[b_names].reset_index()
    b_labels = ["Overall" if n == "all" else ("PCB1" if n.split("/")[-1].lower() == "pcb1" else n.split("/")[-1].capitalize()) for n in b_names]
    y_b = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.65])

    ax_b.grid(axis="x", color=LINE, lw=0.5, alpha=0.65, zorder=0)
    ax_b.axvline(0.0, color=LINE, lw=0.75, zorder=1)
    ax_b.axhline(7.825, color=LINE, lw=0.75, zorder=1)

    for i, row in cr_b.iterrows():
        rp, cp = float(row["row_pp"]), float(row["col_pp"])
        is_all = i == len(b_names) - 1
        ax_b.plot([cp, rp], [y_b[i], y_b[i]], color=GRAY if is_all else LINE, lw=1.65 if is_all else 1.3, zorder=2)
        ax_b.plot(
            rp,
            y_b[i],
            marker="o",
            ms=6.0 if is_all else 5.2,
            color=BLUE,
            mec="white",
            mew=0.55,
            ls="none",
            zorder=4,
        )
        ax_b.plot(
            cp,
            y_b[i],
            marker="s",
            ms=5.2 if is_all else 4.6,
            color=RED,
            mec="white",
            mew=0.55,
            ls="none",
            zorder=4,
        )

    b_max = float(max(cr_b["row_pp"].max(), cr_b["col_pp"].max()))
    ax_b.set_xlim(-0.045 * b_max, b_max * 1.09)
    ax_b.set_ylim(y_b[-1] + 0.65, -0.65)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(b_labels)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    b_ticks = [t for t in ax_b.get_xticks() if 0.0 <= t <= b_max * 1.09]
    ax_b.set_xticks(b_ticks)
    ax_b.set_xlabel("Mean |ΔDice| (pp)", labelpad=4)
    ax_b.legend(
        handles=[
            Line2D([0], [0], ls="none", marker="o", ms=5.2, color=BLUE, mec="white", mew=0.5, label="Budget swap"),
            Line2D([0], [0], ls="none", marker="s", ms=4.7, color=RED, mec="white", mew=0.5, label="Ranking swap"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    # Cohorts for panels c & d
    cohorts = [
        ("both", "All joint alarms"),
        ("clean", "No fallback"),
        ("exceptions", "Any fallback"),
    ]
    cr_cd = cr.loc[cr["scope"] == "all"].set_index("cohort").loc[[k for k, _ in cohorts]].reset_index()
    n_col = next((c for c in ("n_pairs", "n_images", "n_obs", "n", "count", "pairs") if c in cr_cd.columns), None)
    if n_col is not None and cr_cd[n_col].notna().all():
        c_labels = [f"{lbl}\n(n = {int(round(float(v))):,})" for (_, lbl), v in zip(cohorts, cr_cd[n_col])]
    else:
        c_labels = [lbl for _, lbl in cohorts]
    y_cd = np.arange(len(cohorts), dtype=float)

    # Panel c: bound vs observed horizontal bars
    ax_c.grid(axis="x", color=LINE, lw=0.5, alpha=0.65, zorder=0)
    for sep in (0.5, 1.5):
        ax_c.axhline(sep, color=LINE, lw=0.65, alpha=0.85, zorder=1)

    bar_h_c = 0.27
    off_c = 0.175
    for i, row in cr_cd.iterrows():
        specs = [
            (y_cd[i] - off_c, float(row["row_pp"]), float(row["row_capacity"]), BLUE, BLUE_LT, "o", 4.8),
            (y_cd[i] + off_c, float(row["col_pp"]), float(row["col_capacity"]), RED, RED_LT, "s", 4.3),
        ]
        for y_pos, obs, cap, col, col_lt, mk, ms in specs:
            ax_c.barh(y_pos, cap, height=bar_h_c, color=col_lt, edgecolor=col, lw=0.8, zorder=2)
            ax_c.barh(y_pos, obs, height=bar_h_c, color=col, edgecolor="none", zorder=3)
            ax_c.plot(cap, y_pos, marker=mk, ms=ms, mfc="white", mec=col, mew=1.0, ls="none", clip_on=False, zorder=4)
            ax_c.plot(obs, y_pos, marker=mk, ms=ms, mfc=col, mec="white", mew=0.6, ls="none", clip_on=False, zorder=5)

    c_max = float(
        max(
            cr_cd["row_capacity"].max(),
            cr_cd["col_capacity"].max(),
            cr_cd["row_pp"].max(),
            cr_cd["col_pp"].max(),
        )
    )
    ax_c.set_xlim(0.0, c_max * 1.10)
    ax_c.set_ylim(2.55, -0.55)
    ax_c.set_yticks(y_cd)
    ax_c.set_yticklabels(c_labels)
    ax_c.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    c_handles = [
        (Patch(fc=BLUE, ec="none"), Line2D([0], [0], ls="none", marker="o", ms=4.4, mfc=BLUE, mec="white", mew=0.55)),
        (Patch(fc=RED, ec="none"), Line2D([0], [0], ls="none", marker="s", ms=4.0, mfc=RED, mec="white", mew=0.55)),
        (Patch(fc=GRAY, ec="none"), Line2D([0], [0], ls="none", marker="o", ms=4.4, mfc=GRAY, mec="white", mew=0.55)),
        (Patch(fc=GRAY_LT, ec=GRAY, lw=0.8), Line2D([0], [0], ls="none", marker="o", ms=4.4, mfc="white", mec=GRAY, mew=1.0)),
    ]
    ax_c.legend(
        handles=c_handles,
        labels=["Budget", "Ranking", "Observed", "Bound"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=1.1,
        labelspacing=0.25,
        borderaxespad=0.0,
    )

    # Panel d: squared-deviation shares on a unified 0-100% scale
    bar_h_d = 0.22
    offs_d = (-0.255, 0.0, 0.255)
    d_cols = ("row_pct", "col_pct", "interaction_pct")
    d_colors = (BLUE, RED, TEAL)
    d_markers = ("o", "s", "^")
    d_ms = (4.5, 4.1, 4.7)

    ax_d = fig.add_axes([0.585, 0.095, 0.385, 0.335])
    ax_d.grid(axis="x", color=LINE, lw=0.5, alpha=0.65, zorder=0)
    for sep in (0.5, 1.5):
        ax_d.axhline(sep, color=LINE, lw=0.65, alpha=0.85, zorder=1)
    for i, (_, row) in enumerate(cr_cd.iterrows()):
        for off, cname, col, mk, ms in zip(offs_d, d_cols, d_colors, d_markers, d_ms):
            val = float(row[cname])
            y_pos = y_cd[i] + off
            ax_d.barh(y_pos, val, height=bar_h_d, color=col, edgecolor="none", zorder=3)
            ax_d.plot(val, y_pos, marker=mk, ms=ms, mfc=col, mec="white", mew=0.55, ls="none", clip_on=False, zorder=4)
            if val > 50.0:
                ax_d.annotate(f"{val:.1f}%", (val, y_pos), xytext=(-6.0, 0), textcoords="offset points", ha="right", va="center", fontsize=8.0, color="white", zorder=5)
            else:
                ax_d.annotate(f"{val:.1f}%", (val, y_pos), xytext=(5.5, 0), textcoords="offset points", ha="left", va="center", fontsize=8.0, color=INK, zorder=5)
    ax_d.set_xlim(0.0, 100.0)
    ax_d.set_ylim(2.55, -0.55)
    ax_d.set_yticks(y_cd)
    ax_d.set_yticklabels([])
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d_leg = ax_d

    d_handles = [
        (Patch(fc=BLUE, ec="none"), Line2D([0], [0], ls="none", marker="o", ms=4.3, mfc=BLUE, mec="white", mew=0.55)),
        (Patch(fc=RED, ec="none"), Line2D([0], [0], ls="none", marker="s", ms=3.9, mfc=RED, mec="white", mew=0.55)),
        (Patch(fc=TEAL, ec="none"), Line2D([0], [0], ls="none", marker="^", ms=4.5, mfc=TEAL, mec="white", mew=0.55)),
    ]
    ax_d_leg.legend(
        handles=d_handles,
        labels=["Budget", "Ranking", "Interaction"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.85,
        borderaxespad=0.0,
    )

    fig.text(0.5 * (0.172 + 0.530), 0.022, "Mean |ΔDice| (pp)", ha="center", va="bottom", fontsize=8.5, color=INK)
    fig.text(0.5 * (0.585 + 0.975), 0.022, "Squared-deviation share (%)", ha="center", va="bottom", fontsize=8.5, color=INK)

    for lbl, x, y in (
        ("a", 0.012, 0.942),
        ("b", 0.520, 0.942),
        ("c", 0.012, 0.464),
        ("d", 0.548, 0.464),
    ):
        fig.text(x, y, lbl, fontsize=11.0, fontweight="bold", color=INK, ha="left", va="bottom")

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig4.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
