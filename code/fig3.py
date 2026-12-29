# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "output/tables"
FIG = ROOT / "figures"
DATA = ROOT / "data"

BG = "#FFFFFF"
INK = "#192F42"
BLUE = "#216782"
RED = "#BB4D31"
TEAL = "#087A70"
GRAY = "#586879"
LIGHT = "#C4CFD6"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "text.usetex": False,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.75,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.0,
    }
)


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)

    areas = pd.read_csv(TAB / "example_areas.csv")
    areas["rank"] = pd.to_numeric(areas["rank"])
    areas["prob"] = pd.to_numeric(areas["prob"])

    curve = pd.read_csv(TAB / "example_curve.csv")
    curve["g"] = pd.to_numeric(curve["g"])
    curve["cap_pp"] = pd.to_numeric(curve["cap_pp"])
    curve["observed_pp"] = pd.to_numeric(curve["observed_pp"])
    curve = curve.sort_values("g").reset_index(drop=True)

    summary = pd.read_csv(TAB / "finite_summary.csv")

    W, H = 174.0, 144.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def rect(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / W, y / H, w / W, h / H]

    ax_a = fig.add_axes(rect(22.0, 86.5, 61.0, 42.0))
    ax_b = fig.add_axes(rect(104.0, 86.5, 64.5, 42.0))
    ax_c = fig.add_axes(rect(22.0, 13.0, 146.5, 46.5))

    for label, x_mm, y_mm in (("a", 3.0, 140.0), ("b", 86.5, 140.0), ("c", 3.0, 69.5)):
        fig.text(
            x_mm / W,
            y_mm / H,
            label,
            fontsize=11.0,
            fontweight="bold",
            color=INK,
            ha="left",
            va="top",
        )

    # Panel a: discrete mass over threshold ranks 2..10 and pooled tail >=11
    style_axes(ax_a)
    ranks_main = np.arange(2, 11)
    by_rank = areas.groupby("rank")["prob"].sum() * 100.0
    main_pct = by_rank.reindex(ranks_main, fill_value=0.0).to_numpy(dtype=float)
    tail_pct = float(areas.loc[areas["rank"] >= 11, "prob"].sum() * 100.0)

    x_main = np.arange(len(ranks_main), dtype=float)
    x_tail = 9.35

    ax_a.yaxis.grid(True, color=LIGHT, lw=0.6, alpha=0.75, zorder=0)
    ax_a.axvline(8.65, color=LIGHT, ls="--", lw=0.9, zorder=1)
    ax_a.vlines(x_main, 0.0, main_pct, color=BLUE, lw=1.8, zorder=3)
    ax_a.plot(
        x_main,
        main_pct,
        "o",
        color=BLUE,
        ms=4.8,
        mec=BG,
        mew=0.6,
        zorder=4,
    )
    ax_a.bar(
        [x_tail],
        [tail_pct],
        width=0.58,
        color="#DCE3E8",
        edgecolor=GRAY,
        lw=1.0,
        zorder=3,
    )

    ymax_a = max(float(main_pct.max()), tail_pct, 1.0)
    step_a = 20.0 if ymax_a > 50 else (10.0 if ymax_a > 22 else (5.0 if ymax_a > 10 else 2.0))
    ytop_a = float(np.ceil((ymax_a * 1.18) / step_a) * step_a)
    ax_a.set_ylim(0.0, ytop_a)
    ax_a.set_yticks(np.arange(0.0, ytop_a + 1e-6, step_a))
    ax_a.text(
        x_tail,
        tail_pct + 0.025 * ytop_a,
        f"{tail_pct:.1f}%",
        fontsize=8.0,
        color=GRAY,
        ha="center",
        va="bottom",
    )

    ax_a.set_xlim(-0.6, 10.1)
    ax_a.set_xticks(np.append(x_main, x_tail))
    ax_a.set_xticklabels([str(r) for r in ranks_main] + ["≥11"])
    ax_a.set_xlabel("Threshold rank", labelpad=4.0)
    ax_a.set_ylabel("Probability mass (%)", labelpad=4.0)

    handles_a = [
        Line2D([0], [0], color=BLUE, lw=1.8, marker="o", ms=4.8, mec=BG, mew=0.6, label="Single rank"),
        Patch(facecolor="#DCE3E8", edgecolor=GRAY, lw=1.0, label="Pooled tail (≥11)"),
    ]
    ax_a.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.04),
        ncol=2,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.45,
        columnspacing=0.95,
        borderaxespad=0.0,
    )

    # Panel b: theoretical Dice cap curve vs reference pixel count
    style_axes(ax_b)
    opt_row = curve.loc[as_bool(curve["optimum"])].iloc[0]
    act_row = curve.loc[as_bool(curve["actual"])].iloc[0]
    g_opt, cap_opt = float(opt_row["g"]), float(opt_row["cap_pp"])
    g_act, cap_act = float(act_row["g"]), float(act_row["cap_pp"])
    obs_val = float(act_row["observed_pp"])

    ax_b.yaxis.grid(True, color=LIGHT, lw=0.6, alpha=0.75, zorder=0)
    ax_b.plot([g_opt, g_opt], [0.0, cap_opt], color=TEAL, ls=":", lw=0.85, alpha=0.75, zorder=1)
    ax_b.plot([g_act, g_act], [0.0, cap_act], color=GRAY, ls=":", lw=0.85, alpha=0.85, zorder=1)
    h_curve = ax_b.plot(curve["g"], curve["cap_pp"], color=BLUE, lw=1.75, zorder=3, label="Upper bound")[0]
    ax_b.plot([g_act, g_act], [obs_val, cap_act], color=INK, lw=1.2, zorder=4)

    h_max = ax_b.plot(
        g_opt,
        cap_opt,
        marker="D",
        ms=5.5,
        color=TEAL,
        mec=BG,
        mew=0.75,
        ls="none",
        zorder=5,
        label="Maximum",
    )[0]
    h_bound = ax_b.plot(
        g_act,
        cap_act,
        marker="s",
        ms=7.4,
        mfc="none",
        mec=INK,
        mew=1.4,
        ls="none",
        zorder=6,
        label="Bound at actual size",
    )[0]
    h_obs = ax_b.plot(
        g_act,
        obs_val,
        marker="o",
        ms=4.1,
        color=RED,
        mec=BG,
        mew=0.45,
        ls="none",
        zorder=7,
        label="Observed",
    )[0]

    ax_b.set_xscale("log")
    ax_b.set_xlim(float(curve["g"].min()) * 0.8, float(curve["g"].max()) * 1.25)
    ax_b.xaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax_b.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_b.xaxis.set_minor_formatter(NullFormatter())

    ymax_b = max(float(curve["cap_pp"].max()), obs_val, 10.0)
    step_b = 20.0 if ymax_b > 45 else 10.0
    ytop_b = min(100.0, float(np.ceil((ymax_b + 3.0) / step_b) * step_b))
    ax_b.set_ylim(0.0, 104.0 if ymax_b > 95.0 else ytop_b * 1.04)
    ax_b.set_yticks(np.arange(0.0, ytop_b + 1e-6, step_b))
    ax_b.set_xlabel("Pixel count of reference", labelpad=4.0)
    ax_b.set_ylabel("Expected Dice (%)", labelpad=4.0)

    ax_b.legend(
        handles=[h_curve, h_bound, h_max, h_obs],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.03),
        ncol=2,
        frameon=False,
        handlelength=1.35,
        handletextpad=0.45,
        columnspacing=0.9,
        labelspacing=0.3,
        borderaxespad=0.0,
    )

    # Panel c: full-width stacked horizontal decomposition across categories and Overall
    style_axes(ax_c)
    cat_spec = [
        ("cat", "mvtec_ad/bottle", "Bottle"),
        ("cat", "mvtec_ad/capsule", "Capsule"),
        ("cat", "mvtec_ad/carpet", "Carpet"),
        ("cat", "mvtec_ad/screw", "Screw"),
        ("cat", "visa/candle", "Candle"),
        ("cat", "visa/capsules", "Capsules"),
        ("cat", "visa/cashew", "Cashew"),
        ("cat", "visa/pcb1", "PCB1"),
        ("all", "all", "Overall"),
    ]
    rows = []
    for scope, name, label in cat_spec:
        hit = summary.loc[(summary["scope"] == scope) & (summary["name"] == name)]
        row = hit.iloc[0].to_dict()
        row["_label"] = label
        rows.append(row)
    df_c = pd.DataFrame(rows)

    parts = [
        ("dice", "Observed Dice", INK, BG, BG, 2),
        ("space", "Spatial shortfall", TEAL, BG, BG, 2),
        ("size", "GT area mismatch", "#9EB5C4", BG, INK, 2),
        ("spread", "Chain area variation (sharp lower bound)", RED, BG, BG, 4),
        ("silent", "Silence", "#E5EAEF", "#B7C4CD", INK, 2),
    ]

    y_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.55])
    bar_h = np.array([0.66] * 8 + [0.74])

    ax_c.xaxis.grid(True, color=LIGHT, lw=0.6, alpha=0.65, zorder=0)
    ax_c.axhline(7.78, color=LIGHT, lw=0.9, ls="--", zorder=1)

    left = np.zeros(len(df_c), dtype=float)
    legend_patches = []
    for col, label, fc, ec, tc, z in parts:
        vals = pd.to_numeric(df_c[col]).to_numpy(dtype=float)
        ax_c.barh(
            y_pos,
            vals,
            left=left,
            height=bar_h,
            color=fc,
            edgecolor=ec,
            linewidth=0.7,
            zorder=z,
        )
        ov_val = float(vals[-1])
        ov_cx = float(left[-1] + ov_val / 2.0)
        fw = "bold" if col == "spread" else "normal"
        if ov_val >= 5.0:
            ax_c.text(
                ov_cx,
                y_pos[-1],
                f"{ov_val:.1f}",
                fontsize=8.0,
                fontweight=fw,
                color=tc,
                ha="center",
                va="center",
                zorder=6,
            )
        else:
            ax_c.text(
                ov_cx,
                y_pos[-1] + 0.52,
                f"{ov_val:.1f}",
                fontsize=8.0,
                fontweight=fw,
                color=INK,
                ha="center",
                va="top",
                zorder=6,
            )
        left += vals
        legend_patches.append(Patch(facecolor=fc, edgecolor=ec if col == "silent" else "none", lw=0.7, label=label))

    ax_c.set_xlim(0.0, 100.0)
    ax_c.set_xticks(np.arange(0, 101, 20))
    ax_c.set_ylim(9.25, -0.65)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(df_c["_label"].tolist(), fontsize=8.5)
    ax_c.tick_params(axis="y", length=0, pad=5.0)
    ax_c.get_yticklabels()[-1].set_fontweight("bold")
    ax_c.set_xlabel("Expected Dice and shortfall (%)", labelpad=4.0)

    order_leg = [0, 3, 1, 4, 2]
    leg_c = ax_c.legend(
        handles=[legend_patches[i] for i in order_leg],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        ncol=3,
        frameon=False,
        handlelength=1.15,
        handleheight=0.85,
        handletextpad=0.45,
        columnspacing=1.35,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    leg_c.get_texts()[1].set_fontweight("bold")

    fig.savefig(FIG / "fig3.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
