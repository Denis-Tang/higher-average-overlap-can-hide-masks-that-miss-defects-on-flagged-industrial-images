# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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

W_MM, H_MM = 174.0, 129.0


def mm_rect(x: float, y: float, w: float, h: float) -> list[float]:
    return [x / W_MM, y / H_MM, w / W_MM, h / H_MM]


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8, length=3.0, width=0.7, pad=2.5)
    ax.set_axisbelow(True)


def fmt_cat(name: str) -> str:
    raw = str(name).split("/", 1)[-1]
    return "PCB1" if raw.lower() == "pcb1" else raw.capitalize()


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.usetex": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "hatch.linewidth": 0.45,
        }
    )

    rp = pd.read_csv(TAB / "rank_pairs.csv")
    al = pd.read_csv(TAB / "alarm_law.csv")
    at = pd.read_csv(TAB / "atoms.csv")
    fs = pd.read_csv(TAB / "finite_summary.csv")

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), facecolor="white")
    ax_a = fig.add_axes(mm_rect(14.0, 75.5, 68.5, 42.5))
    ax_b = fig.add_axes(mm_rect(104.0, 75.5, 66.5, 42.5))
    ax_c = fig.add_axes(mm_rect(14.0, 12.5, 68.5, 42.5))
    ax_d = fig.add_axes(mm_rect(104.0, 12.5, 66.5, 42.5))

    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: rank-pair probability distribution
    rp_scale = 100.0 if rp["prob"].sum() <= 1.5 else 1.0
    rp_plot = rp.assign(
        prob_pct=rp["prob"] * rp_scale,
        j_bin=np.where(rp["j"] <= 10, rp["j"].astype(int).astype(str), "\u226511"),
    )
    bins = [str(k) for k in range(4, 11)] + ["\u226511"]
    piv = (
        rp_plot.groupby(["j_bin", "i"], observed=False)["prob_pct"]
        .sum()
        .unstack("i")
        .reindex(bins)
        .fillna(0.0)
    )
    x_a = np.arange(len(bins), dtype=float)
    bw = 0.37
    ax_a.bar(
        x_a - bw / 2,
        piv[2].to_numpy(),
        width=bw,
        color=BLUE,
        edgecolor="white",
        linewidth=0.45,
        label="i = 2",
        zorder=3,
    )
    ax_a.bar(
        x_a + bw / 2,
        piv[3].to_numpy(),
        width=bw,
        color=RED,
        edgecolor="white",
        linewidth=0.45,
        hatch="///",
        label="i = 3",
        zorder=3,
    )
    ax_a.axvline(6.5, color=LIGHT, linestyle="--", linewidth=0.75, zorder=2)
    ymax_a = max(30.0, float(np.ceil((piv.to_numpy().max() + 1.5) / 5.0) * 5.0))
    ax_a.set_ylim(0, ymax_a)
    ax_a.set_xlim(-0.6, len(bins) - 0.4)
    ax_a.set_xticks(x_a, bins)
    ax_a.set_yticks(np.arange(0, ymax_a + 0.1, 5.0))
    ax_a.yaxis.grid(True, color="#E6ECEF", linewidth=0.55, zorder=0)
    ax_a.set_xlabel("Lower cutoff rank, j", fontsize=9, labelpad=3)
    ax_a.set_ylabel("Probability (%)", fontsize=9, labelpad=3)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.4,
    )

    # Panel b: exact alarm-concordance law for h = 0..9
    al_sub = al.loc[al["h"].between(0, 9)].sort_values("h").copy()
    tot = (al_sub["both"] + al_sub["one"] + al_sub["none"]).to_numpy(dtype=float)
    p_both = 100.0 * al_sub["both"].to_numpy(dtype=float) / tot
    p_one = 100.0 * al_sub["one"].to_numpy(dtype=float) / tot
    p_none = 100.0 * al_sub["none"].to_numpy(dtype=float) / tot
    h_vals = al_sub["h"].to_numpy(dtype=float)
    w_b = 0.62

    m_both = p_both > 1e-9
    m_one = p_one > 1e-9
    m_none = p_none > 1e-9

    if m_both.any():
        ax_b.bar(
            h_vals[m_both],
            p_both[m_both],
            width=w_b,
            color=BLUE,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
    if m_one.any():
        ax_b.bar(
            h_vals[m_one],
            p_one[m_one],
            bottom=p_both[m_one],
            width=w_b,
            color=RED,
            edgecolor="white",
            linewidth=0.45,
            hatch="///",
            zorder=3,
        )
    if m_none.any():
        ax_b.bar(
            h_vals[m_none],
            p_none[m_none],
            bottom=(p_both + p_one)[m_none],
            width=w_b,
            color=LIGHT,
            edgecolor="#94A4B0",
            linewidth=0.4,
            zorder=3,
        )

    ax_b.set_xlim(-0.6, 9.6)
    ax_b.set_ylim(0, 100)
    ax_b.set_xticks(np.arange(0, 10))
    ax_b.set_yticks(np.arange(0, 101, 20))
    ax_b.yaxis.grid(True, color="#E6ECEF", linewidth=0.55, zorder=0)
    ax_b.set_xlabel("Calibration scores \u2265 test score, h", fontsize=9, labelpad=3)
    ax_b.set_ylabel("Probability (%)", fontsize=9, labelpad=3)
    handles_b = [
        Patch(facecolor=BLUE, edgecolor="white", linewidth=0.45, label="Both"),
        Patch(
            facecolor=RED,
            edgecolor="white",
            linewidth=0.45,
            hatch="///",
            label="Exactly one",
        ),
        Patch(facecolor=LIGHT, edgecolor="#94A4B0", linewidth=0.4, label="Neither"),
    ]
    ax_b.legend(
        handles=handles_b,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.95,
    )

    # Panel c: conditional mean |ΔDice| across rank pairs
    ax_c.axvspan(3.5, 10.5, color=LIGHT, alpha=0.28, linewidth=0, zorder=0)
    ax_c.axvline(10.5, color=LIGHT, linestyle="--", linewidth=0.75, zorder=1)

    c_styles = {
        2: (BLUE, "-", "o"),
        3: (RED, "--", "s"),
    }
    for i_val in (2, 3):
        sub = (
            at.loc[at["i"] == i_val, ["j", "common_pp"]]
            .dropna()
            .sort_values("j")
        )
        col, ls, mk = c_styles[i_val]
        ax_c.plot(
            sub["j"].to_numpy(),
            sub["common_pp"].to_numpy(),
            color=col,
            linestyle=ls,
            linewidth=1.3,
            zorder=3,
        )
        core = sub.loc[sub["j"] <= 10]
        tail = sub.loc[sub["j"] >= 11]
        ax_c.plot(
            core["j"].to_numpy(),
            core["common_pp"].to_numpy(),
            linestyle="none",
            marker=mk,
            markersize=3.6,
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=4,
        )
        ax_c.plot(
            tail["j"].to_numpy(),
            tail["common_pp"].to_numpy(),
            linestyle="none",
            marker=mk,
            markersize=2.3,
            markerfacecolor="white",
            markeredgecolor=col,
            markeredgewidth=0.7,
            zorder=4,
        )

    ymax_c = max(32.0, float(np.ceil((at["common_pp"].max() + 1.5) / 5.0) * 5.0))
    ax_c.set_ylim(0, ymax_c)
    ax_c.set_xlim(3.0, 42.0)
    ax_c.set_xticks([4, 10, 20, 30, 40])
    step_c = 5.0 if ymax_c <= 35.0 else 10.0
    ax_c.set_yticks(np.arange(0, ymax_c + 0.1, step_c))
    ax_c.yaxis.grid(True, color="#E6ECEF", linewidth=0.55, zorder=0)
    ax_c.set_xlabel("Lower cutoff rank, j", fontsize=9, labelpad=3)
    ax_c.set_ylabel("Mean |\u0394Dice| (pp)", fontsize=9, labelpad=3)

    core_pct = float(rp_plot.loc[rp_plot["j"] <= 10, "prob_pct"].sum())
    core_max = float(at.loc[at["j"] <= 10, "common_pp"].max())
    if core_max < 0.72 * ymax_c:
        y_txt, va_txt = 0.95 * ymax_c, "top"
    else:
        y_txt, va_txt = 0.05 * ymax_c, "bottom"
    ax_c.text(
        7.0,
        y_txt,
        f"j \u2264 10\n{core_pct:.1f}%",
        ha="center",
        va=va_txt,
        fontsize=8,
        color=GRAY,
        linespacing=1.15,
        zorder=5,
    )
    handles_c = [
        Line2D(
            [0],
            [0],
            color=BLUE,
            linestyle="-",
            linewidth=1.3,
            marker="o",
            markersize=4.0,
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label="i = 2",
        ),
        Line2D(
            [0],
            [0],
            color=RED,
            linestyle="--",
            linewidth=1.3,
            marker="s",
            markersize=3.8,
            markerfacecolor=RED,
            markeredgecolor="white",
            markeredgewidth=0.4,
            label="i = 3",
        ),
    ]
    ax_c.legend(
        handles=handles_c,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.4,
    )

    # Panel d: finite-sample summary across categories and overall
    cats = (
        fs.loc[fs["scope"] == "cat"]
        .sort_values(["law_pp", "name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    overall = fs.loc[fs["scope"] == "all"].iloc[0]

    y_cats = np.arange(len(cats) - 1, -1, -1, dtype=float)
    y_sep = -0.85
    y_all = -1.7

    for y in list(y_cats) + [y_all]:
        ax_d.axhline(y, color="#EFF3F5", linewidth=0.55, zorder=0)
    ax_d.axhline(y_sep, color=LIGHT, linestyle="--", linewidth=0.8, zorder=1)

    for idx, row in cats.iterrows():
        y = y_cats[idx]
        vals = [row["independent_pp"], row["law_pp"], row["observed_pp"]]
        ax_d.plot([min(vals), max(vals)], [y, y], color=LIGHT, linewidth=1.35, zorder=2)

    ov_vals = [overall["independent_pp"], overall["law_pp"], overall["observed_pp"]]
    ax_d.plot([min(ov_vals), max(ov_vals)], [y_all, y_all], color=GRAY, linewidth=1.65, zorder=2)

    ax_d.plot(
        cats["independent_pp"].to_numpy(),
        y_cats,
        linestyle="none",
        marker="D",
        markersize=4.4,
        markerfacecolor="white",
        markeredgecolor=TEAL,
        markeredgewidth=1.05,
        zorder=4,
    )
    ax_d.plot(
        cats["law_pp"].to_numpy(),
        y_cats,
        linestyle="none",
        marker="o",
        markersize=5.2,
        markerfacecolor=BLUE,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )
    ax_d.plot(
        cats["observed_pp"].to_numpy(),
        y_cats,
        linestyle="none",
        marker="s",
        markersize=4.6,
        markerfacecolor=RED,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=4,
    )

    ax_d.plot(
        overall["independent_pp"],
        y_all,
        linestyle="none",
        marker="D",
        markersize=5.1,
        markerfacecolor="white",
        markeredgecolor=TEAL,
        markeredgewidth=1.15,
        zorder=5,
    )
    ax_d.plot(
        overall["law_pp"],
        y_all,
        linestyle="none",
        marker="o",
        markersize=5.9,
        markerfacecolor=BLUE,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=5,
    )
    ax_d.plot(
        overall["observed_pp"],
        y_all,
        linestyle="none",
        marker="s",
        markersize=5.3,
        markerfacecolor=RED,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=5,
    )

    xmax_d = float(
        max(
            cats[["independent_pp", "law_pp", "observed_pp"]].to_numpy().max(),
            max(ov_vals),
        )
    )
    x_hi_d = max(16.0, float(np.ceil((xmax_d + 0.8) / 2.0) * 2.0))
    ax_d.set_xlim(0, x_hi_d)
    ax_d.set_ylim(-2.35, len(cats) - 0.35)
    ax_d.set_xticks(np.arange(0, x_hi_d + 0.1, 2.0))
    ax_d.set_yticks(list(y_cats) + [y_all], [fmt_cat(n) for n in cats["name"]] + ["Overall"])
    ax_d.get_yticklabels()[-1].set_fontweight("bold")
    ax_d.xaxis.grid(True, color="#E6ECEF", linewidth=0.55, zorder=0)
    ax_d.set_xlabel("Mean |\u0394Dice| (pp)", fontsize=9, labelpad=3)

    handles_d = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="D",
            markersize=4.5,
            markerfacecolor="white",
            markeredgecolor=TEAL,
            markeredgewidth=1.05,
            label="Independent",
        ),
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=5.2,
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label="Disjoint",
        ),
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="s",
            markersize=4.7,
            markerfacecolor=RED,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label="Observed",
        ),
    ]
    ax_d.legend(
        handles=handles_d,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.9,
    )

    for label, x_mm, y_mm in (
        ("a", 2.2, 121.8),
        ("b", 87.5, 121.8),
        ("c", 2.2, 58.8),
        ("d", 87.5, 58.8),
    ):
        fig.text(
            x_mm / W_MM,
            y_mm / H_MM,
            label,
            fontsize=11,
            fontweight="bold",
            color=INK,
            ha="left",
            va="baseline",
        )

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
