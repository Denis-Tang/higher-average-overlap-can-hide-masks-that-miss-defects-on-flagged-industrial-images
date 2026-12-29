# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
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


def tint(hex_color: str, strength: float) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    rgb = tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return tuple(1.0 - strength * (1.0 - c) for c in rgb)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(TAB / "donor_control.csv")
    if "scope" in df.columns:
        df = df[df["scope"].astype(str) == "all"].copy()
    for col in ("gpu", "device", "hardware", "platform"):
        if col in df.columns:
            mask = df[col].astype(str).str.upper() == "A100"
            if mask.any():
                df = df[mask].copy()
    groups = ["all", "no_touch", "touch", "feasible"]
    df = df[df["group"].isin(groups)].copy()
    return df.set_index("group").loc[groups]


def main() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.usetex": False,
        }
    )

    df = load_data()
    FIG.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(174 / 25.4, 94 / 25.4))

    ax_a = fig.add_axes([0.210, 0.160, 0.325, 0.665])
    ax_b = fig.add_axes([0.580, 0.160, 0.406, 0.785])

    fig.text(0.012, 0.968, "a", fontsize=11, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.562, 0.968, "b", fontsize=11, fontweight="bold", color=INK, va="top", ha="left")

    y_pos = {"all": 3.25, "no_touch": 2.20, "touch": 1.15, "feasible": 0.00}
    y_labels = {
        "all": f"All pairs\n(n = {int(round(df.loc['all', 'n']))})",
        "no_touch": f"Donor no-touch\n(n = {int(round(df.loc['no_touch', 'n']))})",
        "touch": f"Donor touch\n(n = {int(round(df.loc['touch', 'n']))})",
        "feasible": f"Area-feasible\n(grid IoU ≥ 0.5)\n(n = {int(round(df.loc['feasible', 'n']))})",
    }

    series_spec = [
        ("donor", 0.24, INK, "s", "-", 5.2, "Donor (own label)"),
        ("own", 0.00, BLUE, "o", "--", 5.4, "Recipient (own label)"),
        ("matched", -0.24, RED, "^", ":", 5.6, "Recipient (wrong label)"),
    ]

    vmax = float(df[["donor", "own", "matched"]].to_numpy(dtype=float).max())
    need = vmax * 1.20 + 2.5
    step = 10 if need <= 50 else 20
    x_upper = min(100, max(20, int(np.ceil(need / step) * step)))
    x_right = max(float(x_upper), vmax + 0.18 * x_upper)
    x_left = -0.028 * x_upper
    dx = 0.036 * x_upper

    ticks = np.arange(0, x_upper + 1, step)
    for t in ticks:
        if t > 0:
            ax_a.axvline(t, color=LIGHT, lw=0.6, alpha=0.65, zorder=0)
    ax_a.axvline(0, color=GRAY, lw=0.8, zorder=1)

    ax_a.axhline(2.725, color=LIGHT, lw=0.7, ls="-", zorder=0)
    ax_a.axhline(0.575, color=LIGHT, lw=0.8, ls="--", zorder=0)

    for grp, yc in y_pos.items():
        row = df.loc[grp]
        for col, dy, color, marker, ls, ms, _ in series_spec:
            val = float(row[col])
            y = yc + dy
            ax_a.plot([0.0, val], [y, y], color=color, ls=ls, lw=1.1, zorder=2)
            ax_a.plot(
                val,
                y,
                marker=marker,
                ms=ms,
                color=color,
                mec="white",
                mew=0.45,
                ls="None",
                zorder=3,
            )
            ax_a.text(
                val + dx,
                y,
                f"{val:.1f}",
                fontsize=8,
                color=color,
                va="center",
                ha="left",
                zorder=4,
            )

    ax_a.set_xlim(x_left, x_right)
    ax_a.set_ylim(-0.58, 3.78)
    ax_a.set_xticks(ticks)
    ax_a.set_xticklabels([f"{int(t)}" for t in ticks], fontsize=8.5, color=INK)
    ax_a.set_yticks([y_pos[g] for g in ["all", "no_touch", "touch", "feasible"]])
    ax_a.set_yticklabels(
        [y_labels[g] for g in ["all", "no_touch", "touch", "feasible"]],
        fontsize=8,
        color=INK,
        linespacing=1.12,
    )
    ax_a.tick_params(axis="y", length=0, pad=4)
    ax_a.tick_params(axis="x", length=3.2, width=0.8, color=INK, pad=3)
    ax_a.set_xlabel("Mean Dice (%)", fontsize=9, color=INK, labelpad=4)

    for spine in ("top", "right", "left"):
        ax_a.spines[spine].set_visible(False)
    ax_a.spines["bottom"].set_color(INK)
    ax_a.spines["bottom"].set_linewidth(0.8)
    ax_a.spines["bottom"].set_bounds(0, x_upper)

    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            ls=ls,
            lw=1.1,
            marker=marker,
            ms=ms,
            mfc=color,
            mec="white",
            mew=0.45,
            label=label,
        )
        for _, _, color, marker, ls, ms, label in series_spec
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.962),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        handlelength=1.9,
        handletextpad=0.5,
        columnspacing=1.0,
        labelspacing=0.35,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    all_row = df.loc["all"]
    n_tot = int(round(float(all_row["n"])))
    both = int(round(float(all_row["both"])))
    gained = int(round(float(all_row["gained"])))
    lost = int(round(float(all_row["lost"])))
    donor_high = int(round(float(all_row["donor_high"])))
    recip_high = int(round(float(all_row["recipient_high"])))
    neither = n_tot - both - gained - lost
    donor_not = n_tot - donor_high
    recip_not = n_tot - recip_high

    ax_b.set_xlim(-1.55, 3.40)
    ax_b.set_ylim(0.0, 4.05)
    ax_b.axis("off")

    x0, x1, x2, x3 = 0.00, 1.25, 2.50, 3.40
    y0, y1, y2, y3 = 0.00, 0.72, 1.72, 2.72

    cells = [
        (x0, y2, x1 - x0, y3 - y2, tint(BLUE, 0.14), both, "Both", INK, BLUE),
        (x1, y2, x2 - x1, y3 - y2, tint(INK, 0.08), lost, "Donor\nonly", INK, GRAY),
        (x0, y1, x1 - x0, y2 - y1, tint(TEAL, 0.13), gained, "Recipient\nonly", INK, TEAL),
        (x1, y1, x2 - x1, y2 - y1, tint(GRAY, 0.04), neither, "Neither", GRAY, GRAY),
    ]

    for rx, ry, rw, rh, fc, count, tag, num_col, tag_col in cells:
        ax_b.add_patch(Rectangle((rx, ry), rw, rh, facecolor=fc, edgecolor="none", zorder=1))
        cx = rx + rw * 0.5
        cy = ry + rh * 0.5
        ax_b.text(
            cx,
            cy + 0.18,
            f"{count}",
            fontsize=10,
            fontweight="bold",
            color=num_col,
            va="center",
            ha="center",
            zorder=4,
        )
        ax_b.text(
            cx,
            cy - 0.02,
            tag,
            fontsize=8,
            color=tag_col,
            va="top",
            ha="center",
            linespacing=1.08,
            zorder=4,
        )

    ax_b.plot([x0, x3], [y3, y3], color=INK, lw=1.0, zorder=3)
    ax_b.plot([x0, x3], [y0, y0], color=INK, lw=1.0, zorder=3)
    ax_b.plot([x0, x3], [y1, y1], color=GRAY, lw=0.9, zorder=3)
    ax_b.plot([x2, x2], [y0, y3], color=GRAY, lw=0.9, zorder=3)
    ax_b.plot([x1, x1], [y1, y3], color=LIGHT, lw=0.7, zorder=3)
    ax_b.plot([x0, x2], [y2, y2], color=LIGHT, lw=0.7, zorder=3)

    ax_b.text(
        (x0 + x3) * 0.5,
        3.86,
        f"High-overlap counts (n = {n_tot})",
        fontsize=8.5,
        color=GRAY,
        va="center",
        ha="center",
    )
    ax_b.text(
        (x0 + x2) * 0.5,
        3.40,
        "Recipient output",
        fontsize=9,
        fontweight="bold",
        color=INK,
        va="center",
        ha="center",
    )
    ax_b.plot([x0 + 0.06, x2 - 0.06], [3.20, 3.20], color=GRAY, lw=0.7, zorder=3)

    ax_b.text((x0 + x1) * 0.5, 2.96, "High", fontsize=8.5, color=INK, va="center", ha="center")
    ax_b.text((x1 + x2) * 0.5, 2.96, "Not high", fontsize=8.5, color=INK, va="center", ha="center")
    ax_b.text(
        (x2 + x3) * 0.5,
        2.96,
        "Total",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        va="center",
        ha="center",
    )

    ax_b.text(
        -1.33,
        (y1 + y3) * 0.5,
        "Donor output",
        fontsize=9,
        fontweight="bold",
        color=INK,
        rotation=90,
        va="center",
        ha="center",
    )
    ax_b.text(-0.10, (y2 + y3) * 0.5, "High", fontsize=8.5, color=INK, va="center", ha="right")
    ax_b.text(-0.10, (y1 + y2) * 0.5, "Not high", fontsize=8.5, color=INK, va="center", ha="right")
    ax_b.text(
        -0.10,
        (y0 + y1) * 0.5,
        "Total",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        va="center",
        ha="right",
    )

    marginals = [
        ((x2 + x3) * 0.5, (y2 + y3) * 0.5, donor_high),
        ((x2 + x3) * 0.5, (y1 + y2) * 0.5, donor_not),
        ((x0 + x1) * 0.5, (y0 + y1) * 0.5, recip_high),
        ((x1 + x2) * 0.5, (y0 + y1) * 0.5, recip_not),
        ((x2 + x3) * 0.5, (y0 + y1) * 0.5, n_tot),
    ]
    for mx, my, val in marginals:
        ax_b.text(
            mx,
            my,
            f"{val}",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            va="center",
            ha="center",
            zorder=4,
        )

    fig.savefig(FIG / "ed3.pdf", format="pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
