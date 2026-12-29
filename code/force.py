# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "output/tables"
FIG = ROOT / "figures"
DATA = ROOT / "data"

INK = "#192F42"
BLUE = "#216782"
RED = "#BB4D31"
RED_LIGHT = "#E9C1B6"
TEAL = "#087A70"
GRAY = "#586879"
LIGHT = "#C4CFD6"

W_MM, H_MM = 174.0, 133.0
DS_LABELS = {"mvtec_ad": "MVTec AD", "visa": "VisA"}


def rect(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    return [x0 / W_MM, y0 / H_MM, (x1 - x0) / W_MM, (y1 - y0) / H_MM]


def fmt_cat(name: str) -> str:
    if name == "all":
        return "All"
    base = name.split("/")[-1]
    return "PCB1" if base.lower() == "pcb1" else base.capitalize()


def fmt_signed(val: float) -> str:
    return f"{val:+.2f}".replace("-", "\u2212")


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
        "axes.unicode_minus": True,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })

    df_b = pd.read_csv(TAB / "loss_budget.csv")
    df_b = df_b[(df_b["scheme"] == "integrated") & (df_b["scope"].isin(["all", "cat"]))].copy()
    rows = pd.concat(
        [df_b[df_b["scope"] == "cat"], df_b[df_b["scope"] == "all"]],
        ignore_index=True,
    )

    df_r = pd.read_csv(TAB / "loss_ranges.csv")
    df_r = df_r[df_r["domain"] == "all"].set_index("metric")

    groups = ["all" if r["scope"] == "all" else str(r["name"]).split("/")[0] for _, r in rows.iterrows()]
    y_pos, dividers = [], []
    cur = 0.0
    for i, g in enumerate(groups):
        if i > 0 and g != groups[i - 1]:
            gap = 0.85 if g == "all" else 0.70
            dividers.append((cur - 1.0 + (1.0 + gap) / 2.0, g == "all"))
            cur += gap
        y_pos.append(cur)
        cur += 1.0
    y_pos = np.asarray(y_pos, dtype=float)
    labels = [fmt_cat(str(n)) for n in rows["name"]]

    gains = rows["gains"].to_numpy(dtype=float)
    losses = rows["losses"].to_numpy(dtype=float)
    minimum = rows["minimum"].to_numpy(dtype=float)
    cond = rows["conditional"].to_numpy(dtype=float)
    loss_frac = rows["loss_fraction"].to_numpy(dtype=float)
    cell_frac = rows["cell_fraction"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), facecolor="white")
    ax_a = fig.add_axes(rect(27.0, 60.5, 110.5, 119.5))
    ax_b = fig.add_axes(rect(120.5, 60.5, 169.5, 119.5))
    ax_c = fig.add_axes(rect(50.0, 12.0, 169.5, 45.0))

    # Panel a: gains, total losses, forced minimum at fixed q, and conditional net
    bar_h = 0.60
    ax_a.barh(y_pos, gains, height=bar_h, color=TEAL, edgecolor="none", zorder=2)
    ax_a.barh(y_pos, -losses, height=bar_h, color=RED_LIGHT, edgecolor=RED, linewidth=0.7, zorder=2)
    ax_a.barh(y_pos, -minimum, height=bar_h, color=RED, edgecolor="none", zorder=3)
    ax_a.axvline(0.0, color=INK, linewidth=0.9, zorder=4)
    ax_a.plot(
        cond, y_pos, linestyle="none", marker="D", markersize=5.2,
        markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.7, zorder=5,
    )

    x_min_a = min(-11.4, -float(np.max(losses)) - 0.9)
    x_max_a = max(7.0, float(np.max(gains)) + 0.9)
    ax_a.set_xlim(x_min_a, x_max_a)
    ax_a.set_xticks(np.arange(-10, 7, 2))
    ax_a.set_ylim(y_pos[-1] + 0.70, -0.75)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlabel("Native Dice change on shared alarms (pp)", fontsize=8.5, labelpad=4)
    ax_a.grid(axis="x", color=LIGHT, linewidth=0.55, alpha=0.75)
    ax_a.set_axisbelow(True)
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.tick_params(axis="y", length=0, pad=4, labelsize=8.5)
    ax_a.tick_params(axis="x", length=3.0, width=0.8, pad=3, labelsize=8)

    trans_grp = blended_transform_factory(fig.transFigure, ax_a.transData)
    for ds_key in ("mvtec_ad", "visa"):
        idx = [i for i, g in enumerate(groups) if g == ds_key]
        if idx:
            y0, y1 = y_pos[idx[0]] - 0.30, y_pos[idx[-1]] + 0.30
            ax_a.plot([10.0 / W_MM, 10.0 / W_MM], [y0, y1], transform=trans_grp, color=LIGHT, lw=1.0, clip_on=False)
            ax_a.text(
                6.4 / W_MM, 0.5 * (y0 + y1), DS_LABELS[ds_key], transform=trans_grp,
                rotation=90, ha="center", va="center", fontsize=8, color=GRAY, clip_on=False,
            )

    a_handles = [
        Patch(facecolor=TEAL, edgecolor="none", label="Observed gains"),
        Patch(facecolor=RED_LIGHT, edgecolor=RED, linewidth=0.7, label="Observed losses"),
        Patch(facecolor=RED, edgecolor="none", label=r"Forced min. at fixed $q$"),
        Line2D([], [], ls="none", marker="D", ms=5.0, mfc=INK, mec="white", mew=0.7, label="Conditional net"),
    ]
    ax_a.legend(
        handles=a_handles, loc="lower left", bbox_to_anchor=(0.0, 1.025),
        ncol=2, frameon=False, fontsize=8, handlelength=1.25, handleheight=0.85,
        handletextpad=0.45, columnspacing=1.05, labelspacing=0.35, borderaxespad=0.0,
    )

    # Panel b: forced fraction of total losses under fixed q pixels vs fixed k cells
    lo_pair = np.minimum(cell_frac, loss_frac)
    hi_pair = np.maximum(cell_frac, loss_frac)
    ax_b.hlines(y_pos, 0.0, lo_pair, color=LIGHT, linewidth=0.7, linestyle=":", zorder=1)
    ax_b.hlines(y_pos, lo_pair, hi_pair, color=GRAY, linewidth=1.1, alpha=0.75, zorder=2)
    ax_b.plot(
        cell_frac, y_pos, linestyle="none", marker="s", markersize=4.8,
        markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.25, zorder=4,
    )
    ax_b.plot(
        loss_frac, y_pos, linestyle="none", marker="o", markersize=5.2,
        markerfacecolor=RED, markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )

    ax_b.set_xlim(0.0, 103.0)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_ylim(y_pos[-1] + 0.70, -0.75)
    ax_b.set_yticks(y_pos)
    ax_b.set_xlabel("Forced share of losses (%)", fontsize=8.5, labelpad=4)
    ax_b.grid(axis="x", color=LIGHT, linewidth=0.55, alpha=0.75)
    ax_b.set_axisbelow(True)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.tick_params(axis="y", length=0, labelleft=False)
    ax_b.tick_params(axis="x", length=3.0, width=0.8, pad=3, labelsize=8)

    for y_div, is_all in dividers:
        ls, lw = ("-", 0.9) if is_all else (":", 0.75)
        ax_a.axhline(y_div, color=LIGHT, linestyle=ls, linewidth=lw, zorder=1)
        ax_b.axhline(y_div, color=LIGHT, linestyle=ls, linewidth=lw, zorder=1)

    b_handles = [
        Line2D([], [], ls="none", marker="o", ms=5.2, mfc=RED, mec="white", mew=0.6, label=r"Fixed native pixels $q$"),
        Line2D([], [], ls="none", marker="s", ms=4.8, mfc="white", mec=BLUE, mew=1.25, label=r"Fixed 224-grid cells $k$"),
    ]
    ax_b.legend(
        handles=b_handles, loc="lower left", bbox_to_anchor=(0.0, 1.025),
        ncol=1, frameon=False, fontsize=8, handlelength=1.1,
        handletextpad=0.45, labelspacing=0.35, borderaxespad=0.0,
    )

    # Panel c: signed category-equal mean native Dice change (observed vs geometric bounds)
    c_spec = [
        ("conditional", "Observed conditional", INK, "D", INK, "white", 5.3, 0.65),
        ("chain_best", r"Keep $P_2, P_3$, expand $q$", RED, "o", RED, "white", 5.3, 0.65),
        ("pair_best", r"Keep strict $P_i$, expand $q$", RED, "o", RED, "white", 5.3, 0.65),
        ("ceiling_shift", r"Free $q$ native pixels", RED, "o", RED, "white", 5.3, 0.65),
        ("cell_best", r"Free $k$ cells ($224\to$native)", BLUE, "s", "white", BLUE, 4.9, 1.3),
    ]
    c_metrics = [s[0] for s in c_spec]
    y_c = np.arange(len(c_spec), dtype=float)
    x_min_c = min(-5.2, float(df_r.loc[c_metrics, "lo"].min()) - 0.65)
    x_max_c = max(6.8, float(df_r.loc[c_metrics, "hi"].max()) + 1.35)

    ax_c.axvline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=1)
    ax_c.axhline(0.5, color=LIGHT, linewidth=0.8, linestyle=":", zorder=1)

    for yi, (m, _, col, mk, mfc, mec, ms, mew) in zip(y_c, c_spec):
        est = float(df_r.loc[m, "estimate"])
        lo = float(df_r.loc[m, "lo"])
        hi = float(df_r.loc[m, "hi"])
        ax_c.hlines(yi, lo, hi, color=col, linewidth=1.6, zorder=3)
        ax_c.vlines([lo, hi], yi - 0.13, yi + 0.13, color=col, linewidth=1.0, zorder=3)
        ax_c.plot(
            est, yi, linestyle="none", marker=mk, markersize=ms,
            markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew, zorder=4,
        )
        ax_c.text(hi + 0.16, yi, fmt_signed(est), va="center", ha="left", fontsize=8, color=GRAY)

    ax_c.set_xlim(x_min_c, x_max_c)
    ax_c.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_c.set_ylim(len(c_spec) - 0.35, -0.65)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([s[1] for s in c_spec])
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.set_xlabel("Signed category-equal mean native Dice change (pp, 95% interval)", fontsize=8.5, labelpad=4)
    ax_c.grid(axis="x", color=LIGHT, linewidth=0.55, alpha=0.75)
    ax_c.set_axisbelow(True)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.tick_params(axis="y", length=0, pad=4, labelsize=8.5)
    ax_c.tick_params(axis="x", length=3.0, width=0.8, pad=3, labelsize=8)

    c_handles = [
        Line2D([], [], ls="none", marker="D", ms=5.0, mfc=INK, mec="white", mew=0.65, label="Observed"),
        Line2D([], [], ls="none", marker="o", ms=5.1, mfc=RED, mec="white", mew=0.65, label=r"Fixed-$q$ geometric bound"),
        Line2D([], [], ls="none", marker="s", ms=4.7, mfc="white", mec=BLUE, mew=1.3, label=r"Fixed-$k$ geometric bound"),
    ]
    ax_c.legend(
        handles=c_handles, loc="upper right", bbox_to_anchor=(1.0, 1.03),
        frameon=False, fontsize=8, handlelength=1.1, handletextpad=0.45, labelspacing=0.32, borderaxespad=0.2,
    )

    for lbl, x_mm, y_mm in (("a", 2.8, 130.5), ("b", 113.8, 130.5), ("c", 2.8, 46.8)):
        fig.text(x_mm / W_MM, y_mm / H_MM, lbl, fontsize=11, fontweight="bold", ha="left", va="top", color=INK)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "force.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
