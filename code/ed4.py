# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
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

MM = 1.0 / 25.4


def load_panel_a() -> pd.DataFrame:
    df = pd.read_csv(TAB / "historical_calibration.csv")
    for col in ("domain", "source", "bb", "model"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    df = df[df["domain"] == "all"].copy()
    keep_dino = (
        df["source"].isin(["Core", "Real-A"])
        & (df["bb"] == "DINO-B")
        & df["model"].isin(["B", "G"])
    )
    keep_trained = (df["source"] == "Trained") & df["model"].isin(["simplenet", "rd4ad"])
    out = df[keep_dino | keep_trained].copy()
    for col in ("hit", "iou"):
        out[col] = pd.to_numeric(out[col], errors="raise")
    return out.reset_index(drop=True)


def load_panel_b() -> pd.DataFrame:
    df = pd.read_csv(TAB / "resource_groups.csv")
    df["axis"] = df["axis"].fillna("").astype(str).str.strip()
    df["bank"] = df["bank"].fillna("").astype(str).str.strip()
    df["start"] = pd.to_numeric(df["start"], errors="raise").astype(int)
    out = df[
        (df["axis"] == "all") & df["start"].isin([1, 2]) & df["bank"].isin(["B", "G"])
    ].copy()
    for col in ("J", "miss", "far"):
        out[col] = pd.to_numeric(out[col], errors="raise")
    out["_bo"] = out["bank"].map({"B": 0, "G": 1})
    return out.sort_values(["start", "_bo"]).drop(columns="_bo").reset_index(drop=True)


def main() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "text.usetex": False,
            "axes.unicode_minus": True,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.labelsize": 9.0,
            "legend.fontsize": 8.0,
            "text.color": INK,
        }
    )

    df_a = load_panel_a()
    df_b = load_panel_b()

    fig = plt.figure(figsize=(174 * MM, 104 * MM))
    ax_a = fig.add_axes([0.095, 0.155, 0.382, 0.625])
    ax_b = fig.add_axes([0.585, 0.155, 0.387, 0.625])

    for ax in (ax_a, ax_b):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel a: Component vs. peak calibration on identical score maps
    ax_a.grid(True, linestyle=":", linewidth=0.45, color=LIGHT, alpha=0.85, zorder=0)
    ax_a.axvline(0.0, color=GRAY, linestyle="--", linewidth=0.85, zorder=1)
    ax_a.axhline(0.0, color=GRAY, linestyle="--", linewidth=0.85, zorder=1)

    point_spec = {
        ("Core", "B"): ("Core B", BLUE, "o", True, (-14, 18), "right", "bottom", True),
        ("Core", "G"): ("Core G", BLUE, "s", False, (6, 24), "left", "bottom", True),
        ("Real-A", "B"): ("Real-A B", TEAL, "o", True, (6, 20), "left", "bottom", True),
        ("Real-A", "G"): ("Real-A G", TEAL, "s", False, (-2, -20), "center", "top", True),
        ("Trained", "simplenet-DINO-B"): ("SimpleNet (DINO-B)", RED, "^", True, (11, -14), "right", "top", True),
        ("Trained", "simplenet-WRN50"): ("SimpleNet (WRN50)", RED, "^", True, (6, 20), "left", "bottom", True),
        ("Trained", "rd4ad"): ("RD4AD (WRN50)", RED, "^", True, (-8, 0), "right", "center", False),
    }

    for row in df_a.itertuples(index=False):
        key = (row.source, row.model + "-" + row.bb if row.model == "simplenet" else row.model)
        label, color, marker, filled, offset, ha, va, use_line = point_spec[key]
        mfc = color if filled else "white"
        mec = "white" if filled else color
        mew = 0.75 if filled else 1.4
        ms = 6.8 if marker == "^" else (6.4 if filled else 6.0)
        ax_a.plot(
            row.hit,
            row.iou,
            linestyle="none",
            marker=marker,
            markersize=ms,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            zorder=4,
        )
        arrow = (
            dict(arrowstyle="-", color=GRAY, lw=0.65, shrinkA=1.5, shrinkB=4.2)
            if use_line
            else None
        )
        ax_a.annotate(
            label,
            xy=(row.hit, row.iou),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.0,
            color=INK,
            arrowprops=arrow,
            zorder=5,
        )

    x_lo = min(-0.25, float(df_a["hit"].min()) - 0.5)
    x_hi = max(4.02, float(df_a["hit"].max()) + 0.75)
    y_lo = min(-1.16, float(df_a["iou"].min()) - 0.45)
    y_hi = max(1.16, float(df_a["iou"].max()) + 0.28)
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(y_lo, y_hi)
    ax_a.xaxis.set_major_locator(MultipleLocator(1.0))
    ax_a.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_a.set_xlabel("Hit-rate change (pp)", labelpad=4)
    ax_a.set_ylabel("Pooled-grid IoU change (pp)", labelpad=4)

    handles_a = [
        Line2D([0], [0], color=BLUE, lw=3.2, solid_capstyle="butt", label="Core (DINO-B)"),
        Line2D([0], [0], linestyle="none", marker="o", ms=5.6, mfc=INK, mec="white", mew=0.5, label="B (stratified)"),
        Line2D([0], [0], color=TEAL, lw=3.2, solid_capstyle="butt", label="Real-A (DINO-B)"),
        Line2D([0], [0], linestyle="none", marker="s", ms=5.2, mfc="white", mec=INK, mew=1.3, label="G (global)"),
        Line2D([0], [0], linestyle="none", marker="^", ms=6.2, mfc=RED, mec="white", mew=0.5, label="Trained"),
    ]
    fig.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(0.045, 0.798),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=0.9,
        labelspacing=0.35,
        borderaxespad=0.0,
    )

    # Panel b: Reallocating 20 images from memory bank to calibration (G4 P6, C - M)
    ax_b.grid(True, axis="x", linestyle=":", linewidth=0.45, color=LIGHT, alpha=0.85, zorder=0)
    ax_b.axvline(0.0, color=INK, linewidth=0.85, zorder=2)

    metrics = [
        ("J", "IoU, J (+ higher)", BLUE, "o", -0.25),
        ("miss", "Zero-hit miss (− fewer)", RED, "s", 0.0),
        ("far", "Normal FAR (− fewer)", TEAL, "D", 0.25),
    ]

    n_rows = len(df_b)
    for idx in range(n_rows - 1):
        ax_b.axhline(idx + 0.5, color=LIGHT, linewidth=0.65, zorder=0)

    for idx, row in enumerate(df_b.itertuples(index=False)):
        for col, _, color, marker, dy in metrics:
            val = float(getattr(row, col))
            ypos = idx + dy
            ax_b.barh(
                ypos,
                val,
                height=0.115,
                color=color,
                edgecolor="none",
                alpha=0.9,
                zorder=3,
            )
            ax_b.plot(
                val,
                ypos,
                linestyle="none",
                marker=marker,
                markersize=4.7 if marker != "D" else 4.3,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.55,
                zorder=4,
            )
            ax_b.annotate(
                f"{val:+.2f}",
                xy=(val, ypos),
                xytext=(5.5 if val >= 0 else -5.5, 0),
                textcoords="offset points",
                ha="left" if val >= 0 else "right",
                va="center",
                fontsize=8.0,
                color=INK,
                zorder=5,
            )

    vals_b = df_b[["J", "miss", "far"]].to_numpy(dtype=float)
    vmin = min(-1.0, float(np.nanmin(vals_b)))
    vmax = max(3.25, float(np.nanmax(vals_b)))
    span = max(vmax - vmin, 1.0)
    ax_b.set_xlim(vmin - max(1.0, 0.25 * span), vmax + max(1.05, 0.26 * span))
    ax_b.set_ylim(n_rows - 0.45, -0.55)
    ax_b.xaxis.set_major_locator(MultipleLocator(1.0))
    ax_b.set_yticks(np.arange(n_rows))
    ax_b.set_yticklabels([f"S{int(r.start)}, {r.bank}" for r in df_b.itertuples(index=False)])
    ax_b.set_xlabel("Change, C − M (pp)", labelpad=4)
    ax_b.set_ylabel("Start, bank", labelpad=4)

    handles_b = [
        Line2D([0], [0], color=BLUE, lw=2.4, marker="o", ms=4.7, mfc=BLUE, mec="white", mew=0.5, label="IoU, J (+ higher)"),
        Line2D([0], [0], color=TEAL, lw=2.4, marker="D", ms=4.3, mfc=TEAL, mec="white", mew=0.5, label="Normal FAR (− fewer)"),
        Line2D([0], [0], color=RED, lw=2.4, marker="s", ms=4.6, mfc=RED, mec="white", mew=0.5, label="Zero-hit miss (− fewer)"),
    ]
    fig.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(0.535, 0.798),
        ncol=2,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=0.9,
        labelspacing=0.35,
        borderaxespad=0.0,
    )

    fig.text(0.012, 0.968, "a", fontsize=11.0, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(0.045, 0.962, "Component vs. peak (same score map)", fontsize=8.8, ha="left", va="top", color=INK)
    fig.text(0.502, 0.968, "b", fontsize=11.0, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(0.535, 0.962, "G4 P6 (20 images)   Calibration vs. bank (C−M)", fontsize=8.8, ha="left", va="top", color=INK)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ed4.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
