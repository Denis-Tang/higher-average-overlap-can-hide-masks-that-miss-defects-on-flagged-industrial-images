# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUCCESS_CSV = ROOT / "output" / "tables" / "success.csv"
AREA_CSV = ROOT / "output" / "tables" / "success_area.csv"
OUT_PDF = ROOT / "figures" / "success.pdf"

INK = "#192F42"
TEAL = "#087A70"
BLUE = "#216782"
VERMILION = "#BB4D31"
GRAY = "#586879"
PALE_GRID = "#C4CFD6"

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 174.0
FIG_H_MM = 140.0

LEFT_MM = 18.0
RIGHT_MM = 4.5
COL_GAP_MM = 15.5
PANEL_W_MM = (FIG_W_MM - LEFT_MM - COL_GAP_MM - RIGHT_MM) / 2.0
PANEL_H_MM = 40.5
ROW1_BOTTOM_MM = 80.0
ROW2_BOTTOM_MM = 18.0

X_LO = -0.035
X_HI = 1.035
TWO_THIRDS = 2.0 / 3.0

PANELS = [
    {
        "letter": "a",
        "contrast": "loose-strict",
        "title": "Looser vs stricter cutoff",
        "subtitle": "Complementary",
        "col": 0,
        "row": 0,
    },
    {
        "letter": "b",
        "contrast": "T-M",
        "title": "Raw peak vs component cutoff",
        "subtitle": "T \u2212 M, nested",
        "col": 1,
        "row": 0,
    },
    {
        "letter": "c",
        "contrast": "C-M",
        "title": "Reallocated split and cutoff",
        "subtitle": "C \u2212 M, non-nested",
        "col": 0,
        "row": 1,
    },
    {
        "letter": "d",
        "contrast": "D-M",
        "title": "Prespecified development control",
        "subtitle": "D \u2212 M, fixed count",
        "col": 1,
        "row": 1,
    },
]


def rect_mm(x_mm, y_mm, w_mm, h_mm):
    return [x_mm / FIG_W_MM, y_mm / FIG_H_MM, w_mm / FIG_W_MM, h_mm / FIG_H_MM]


def format_signed_pp(value):
    rounded = round(float(value), 2)
    if abs(rounded) < 0.005:
        return "0.00 pp"
    sign = "+" if rounded > 0.0 else "\u2212"
    return f"{sign}{abs(rounded):.2f} pp"


def format_y_tick(value, step):
    if abs(value) < 1e-9:
        return "0"
    sign = "+" if value > 0.0 else "\u2212"
    if step >= 1.0 and abs(step - round(step)) < 1e-9:
        return f"{sign}{int(round(abs(value)))}"
    if abs(step * 10.0 - round(step * 10.0)) < 1e-9:
        return f"{sign}{abs(value):.1f}"
    return f"{sign}{abs(value):.2f}"


def compute_y_axis(raw_min, raw_max):
    lo_data = min(float(raw_min), 0.0)
    hi_data = max(float(raw_max), 0.0)
    span = hi_data - lo_data
    if span <= 0.0:
        return -1.0, 1.0, np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), 0.5

    pad = 0.10 * span
    y_lo = lo_data - pad
    y_hi = hi_data + pad
    total = y_hi - y_lo

    exp = int(np.floor(np.log10(total)))
    candidates = []
    for e in (exp - 2, exp - 1, exp):
        for base, penalty in ((1.0, 0.0), (2.0, 0.0), (5.0, 0.0), (2.5, 0.35)):
            step = base * (10.0 ** e)
            k_min = int(np.ceil(y_lo / step - 1e-9))
            k_max = int(np.floor(y_hi / step + 1e-9))
            n_ticks = k_max - k_min + 1
            if 4 <= n_ticks <= 6 and k_min <= 0 <= k_max:
                t_span = (k_max - k_min) * step
                coverage = t_span / total
                score = abs(n_ticks - 5) * 0.6 + penalty + (1.0 - coverage) * 1.5
                candidates.append((score, step, k_min, k_max))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, step, k_min, k_max = candidates[0]
        if (k_max - k_min + 1) <= 4:
            if (k_min * step - y_lo) > 0.80 * step:
                k_min -= 1
                y_lo = min(y_lo, k_min * step - 0.06 * step)
            if (y_hi - k_max * step) > 0.80 * step:
                k_max += 1
                y_hi = max(y_hi, k_max * step + 0.06 * step)
        ticks = np.arange(k_min, k_max + 1, dtype=float) * step
    else:
        step = 10.0 ** (exp - 1)
        chosen = False
        for e in (exp - 1, exp):
            for base in (1.0, 2.0, 5.0):
                s = base * (10.0 ** e)
                if total / s <= 5.5:
                    step = s
                    chosen = True
                    break
            if chosen:
                break
        k_min = int(np.floor(y_lo / step + 1e-9))
        k_max = int(np.ceil(y_hi / step - 1e-9))
        y_lo = min(y_lo, k_min * step - 0.08 * step)
        y_hi = max(y_hi, k_max * step + 0.08 * step)
        ticks = np.arange(k_min, k_max + 1, dtype=float) * step

    ticks[np.abs(ticks) < 1e-12] = 0.0
    return y_lo, y_hi, ticks, step


def load_tables():
    success_df = pd.read_csv(SUCCESS_CSV)
    area_df = pd.read_csv(AREA_CSV)

    success_df["contrast"] = success_df["contrast"].astype(str).str.strip()
    area_df["contrast"] = area_df["contrast"].astype(str).str.strip()

    for col in ("t", "pp", "family_lo", "family_hi"):
        success_df[col] = pd.to_numeric(success_df[col], errors="raise")
    area_df["net"] = pd.to_numeric(area_df["net"], errors="raise")

    return success_df, area_df


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "text.color": INK,
        }
    )


def main():
    configure_style()
    success_df, area_df = load_tables()

    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=450)
    fig.patch.set_facecolor("white")

    col_x = [LEFT_MM, LEFT_MM + PANEL_W_MM + COL_GAP_MM]
    row_y = [ROW1_BOTTOM_MM, ROW2_BOTTOM_MM]

    x_ticks = [0.0, 0.2, 0.4, TWO_THIRDS, 0.8, 1.0]
    x_labels = ["0", "0.2", "0.4", "2/3", "0.8", "1"]

    frac_x0 = (0.0 - X_LO) / (X_HI - X_LO)
    frac_x23 = (TWO_THIRDS - X_LO) / (X_HI - X_LO)

    band_fill = to_rgba(BLUE, 0.16)
    band_edge = to_rgba(BLUE, 0.36)

    for spec in PANELS:
        contrast = spec["contrast"]
        sub = (
            success_df.loc[success_df["contrast"] == contrast]
            .sort_values("t", kind="mergesort")
            .reset_index(drop=True)
        )
        if sub.empty:
            raise ValueError(f"Missing contrast '{contrast}' in {SUCCESS_CSV}")

        area_rows = area_df.loc[area_df["contrast"] == contrast, "net"]
        if len(area_rows) != 1:
            raise ValueError(f"Expected 1 row for '{contrast}' in {AREA_CSV}, got {len(area_rows)}")
        net_pp = float(area_rows.iloc[0])

        t_vals = sub["t"].to_numpy(dtype=float)
        pp_vals = sub["pp"].to_numpy(dtype=float)
        fam_lo = sub["family_lo"].to_numpy(dtype=float)
        fam_hi = sub["family_hi"].to_numpy(dtype=float)

        idx_t0 = int(np.argmin(np.abs(t_vals - 0.0)))
        idx_t23 = int(np.argmin(np.abs(t_vals - TWO_THIRDS)))
        if abs(t_vals[idx_t0] - 0.0) > 1e-4:
            raise ValueError(f"Missing t=0 sample for '{contrast}'")
        if abs(t_vals[idx_t23] - TWO_THIRDS) > 1e-3:
            raise ValueError(f"Missing t=2/3 sample for '{contrast}'")

        ax_left = col_x[spec["col"]]
        ax_bottom = row_y[spec["row"]]
        ax_top = ax_bottom + PANEL_H_MM

        ax = fig.add_axes(rect_mm(ax_left, ax_bottom, PANEL_W_MM, PANEL_H_MM))
        ax.set_facecolor("white")

        raw_min = min(float(np.min(fam_lo)), float(np.min(pp_vals)), 0.0)
        raw_max = max(float(np.max(fam_hi)), float(np.max(pp_vals)), 0.0)
        y_lo, y_hi, y_ticks, y_step = compute_y_axis(raw_min, raw_max)

        ax.set_xlim(X_LO, X_HI)
        ax.set_ylim(y_lo, y_hi)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK)
        ax.spines["bottom"].set_color(INK)
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)

        for y_tick in y_ticks:
            if abs(y_tick) > 1e-9:
                ax.axhline(y_tick, color=PALE_GRID, linewidth=0.55, linestyle="-", zorder=0.8)

        ax.axvline(
            0.0,
            color=TEAL,
            linewidth=0.8,
            linestyle=(0, (2.6, 2.0)),
            alpha=0.55,
            zorder=1.5,
        )
        ax.axvline(
            TWO_THIRDS,
            color=VERMILION,
            linewidth=0.8,
            linestyle=(0, (2.6, 2.0)),
            alpha=0.55,
            zorder=1.5,
        )

        ax.fill_between(
            t_vals,
            fam_lo,
            fam_hi,
            facecolor=band_fill,
            edgecolor="none",
            zorder=2.0,
            clip_on=False,
        )
        ax.plot(t_vals, fam_lo, color=band_edge, linewidth=0.55, zorder=2.2, clip_on=False)
        ax.plot(t_vals, fam_hi, color=band_edge, linewidth=0.55, zorder=2.2, clip_on=False)

        ax.axhline(0.0, color=INK, linewidth=1.05, linestyle="-", zorder=2.6)

        ax.plot(
            t_vals,
            pp_vals,
            color=BLUE,
            linewidth=1.65,
            solid_joinstyle="round",
            solid_capstyle="round",
            zorder=3.5,
            clip_on=False,
        )

        ax.plot(
            t_vals[idx_t0],
            pp_vals[idx_t0],
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgecolor=TEAL,
            markeredgewidth=1.5,
            linestyle="none",
            zorder=5.0,
            clip_on=False,
        )
        ax.plot(
            t_vals[idx_t23],
            pp_vals[idx_t23],
            marker="D",
            markersize=5.2,
            markerfacecolor=VERMILION,
            markeredgecolor="white",
            markeredgewidth=0.85,
            linestyle="none",
            zorder=5.0,
            clip_on=False,
        )

        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
        ax.tick_params(axis="x", direction="out", length=3.4, width=0.75, pad=2.4, labelsize=8.5)
        for tick in ax.xaxis.get_major_ticks():
            loc = tick.get_loc()
            if abs(loc - 0.0) < 1e-6:
                tick.tick1line.set_color(TEAL)
                tick.tick1line.set_markersize(4.4)
                tick.label1.set_color(TEAL)
                tick.label1.set_fontweight("bold")
            elif abs(loc - TWO_THIRDS) < 1e-3:
                tick.tick1line.set_color(VERMILION)
                tick.tick1line.set_markersize(4.4)
                tick.label1.set_color(VERMILION)
                tick.label1.set_fontweight("bold")
            else:
                tick.label1.set_color(GRAY)

        ax.set_yticks(y_ticks)
        ax.set_yticklabels([format_y_tick(val, y_step) for val in y_ticks])
        ax.tick_params(axis="y", direction="out", length=3.4, width=0.75, pad=2.6, labelsize=8.5)
        for tick in ax.yaxis.get_major_ticks():
            if abs(tick.get_loc()) < 1e-9:
                tick.label1.set_color(INK)
                tick.label1.set_fontweight("bold")
            else:
                tick.label1.set_color(INK)

        fig.text(
            ax_left / FIG_W_MM,
            (ax_top + 6.4) / FIG_H_MM,
            spec["letter"],
            fontsize=11.0,
            fontweight="bold",
            color=INK,
            ha="left",
            va="baseline",
        )
        fig.text(
            (ax_left + 4.4) / FIG_W_MM,
            (ax_top + 6.4) / FIG_H_MM,
            spec["title"],
            fontsize=8.8,
            fontweight="bold",
            color=INK,
            ha="left",
            va="baseline",
        )
        fig.text(
            ax_left / FIG_W_MM,
            (ax_top + 2.1) / FIG_H_MM,
            spec["subtitle"],
            fontsize=7.6,
            color=GRAY,
            ha="left",
            va="baseline",
        )
        fig.text(
            (ax_left + PANEL_W_MM) / FIG_W_MM,
            (ax_top + 2.1) / FIG_H_MM,
            f"\u0394 mean Dice = {format_signed_pp(net_pp)}",
            fontsize=7.6,
            color=INK,
            ha="right",
            va="baseline",
        )

        if spec["row"] == 1:
            x0_mm = ax_left + frac_x0 * PANEL_W_MM
            x23_mm = ax_left + frac_x23 * PANEL_W_MM
            y_anchor_mm = ROW2_BOTTOM_MM - 6.3
            fig.text(
                (x0_mm - 0.8) / FIG_W_MM,
                y_anchor_mm / FIG_H_MM,
                "any contact",
                fontsize=7.5,
                color=TEAL,
                ha="left",
                va="top",
            )
            fig.text(
                x23_mm / FIG_W_MM,
                y_anchor_mm / FIG_H_MM,
                "native IoU > 1/2",
                fontsize=7.5,
                color=VERMILION,
                ha="center",
                va="top",
            )

    grid_center_x_mm = (LEFT_MM + (FIG_W_MM - RIGHT_MM)) / 2.0
    grid_center_y_mm = (ROW2_BOTTOM_MM + (ROW1_BOTTOM_MM + PANEL_H_MM)) / 2.0

    fig.text(
        grid_center_x_mm / FIG_W_MM,
        5.0 / FIG_H_MM,
        "Required native Dice, t",
        fontsize=9.0,
        color=INK,
        ha="center",
        va="center",
    )
    fig.text(
        3.9 / FIG_W_MM,
        grid_center_y_mm / FIG_H_MM,
        "Change in defective images with native Dice > t (pp)",
        fontsize=9.0,
        color=INK,
        ha="center",
        va="center",
        rotation=90,
    )

    key_handles = [
        Patch(
            facecolor=band_fill,
            edgecolor=to_rgba(BLUE, 0.42),
            linewidth=0.55,
            label="Simultaneous envelope",
        ),
        Line2D(
            [0],
            [0],
            color=BLUE,
            linewidth=1.65,
            solid_capstyle="round",
            label="Estimate",
        ),
        Line2D(
            [0],
            [0],
            color="none",
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgecolor=TEAL,
            markeredgewidth=1.5,
            label="t = 0 (any contact)",
        ),
        Line2D(
            [0],
            [0],
            color="none",
            marker="D",
            markersize=4.8,
            markerfacecolor=VERMILION,
            markeredgecolor=VERMILION,
            markeredgewidth=0.0,
            label="t = 2/3 (native IoU > 1/2)",
        ),
    ]
    fig.legend(
        handles=key_handles,
        loc="center",
        bbox_to_anchor=(grid_center_x_mm / FIG_W_MM, 135.7 / FIG_H_MM),
        bbox_transform=fig.transFigure,
        ncol=4,
        frameon=False,
        fontsize=7.6,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.4,
        labelcolor=INK,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
