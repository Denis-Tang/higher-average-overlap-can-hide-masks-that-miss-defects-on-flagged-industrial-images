# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import MaxNLocator, NullLocator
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
TEAL = "#087A70"
GRAY = "#586879"
LIGHT = "#C4CFD6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
    }
)


def as_bool(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).to_numpy() != 0
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "t", "yes"}).to_numpy(dtype=bool)


def format_alias(raw: str) -> str:
    m = re.fullmatch(r"pcb(\d+)", raw.strip(), flags=re.IGNORECASE)
    if m:
        return f"PCB{m.group(1)}"
    return raw.strip().replace("_", " ").capitalize()


def load_cases() -> pd.DataFrame:
    df = pd.read_csv(TAB / "shell_cases.csv")
    for col in ("expansion", "density_margin", "pp", "w"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = (
        df["expansion"].notna()
        & (df["expansion"] > 0)
        & df["density_margin"].notna()
        & df["pp"].notna()
        & df["w"].notna()
        & (df["w"] > 0)
    )
    df = df.loc[valid].copy()
    df["w"] = df["w"] / df["w"].sum()
    df["abs_pp"] = df["pp"].abs()
    df["any_topo"] = (
        as_bool(df["newly_separate"])
        | as_bool(df["merged"])
        | as_bool(df["latent"])
    )
    parts = df["cat"].astype(str).str.split("/", n=1, expand=True)
    df["dataset"] = parts[0].str.strip().str.lower()
    df["alias"] = parts[1].map(format_alias)
    return df


def summarize_categories(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, cat, alias), g in df.groupby(["dataset", "cat", "alias"], sort=False):
        w_all = g["w"].to_numpy(dtype=float)
        a_all = g["abs_pp"].to_numpy(dtype=float)
        mean_all = float(np.sum(w_all * a_all) / np.sum(w_all))
        sub = g.loc[~g["any_topo"]]
        w_sub = sub["w"].to_numpy(dtype=float)
        if w_sub.size > 0 and np.sum(w_sub) > 0:
            mean_excl = float(np.sum(w_sub * sub["abs_pp"].to_numpy(dtype=float)) / np.sum(w_sub))
        else:
            mean_excl = np.nan
        rows.append(
            {
                "dataset": dataset,
                "cat": cat,
                "alias": alias,
                "mean_all": mean_all,
                "mean_excl": mean_excl,
            }
        )
    out = pd.DataFrame(rows)
    order_map = {"mvtec_ad": 0, "visa": 1}
    out["ds_ord"] = out["dataset"].map(lambda k: order_map.get(k, 2))
    out = out.sort_values(["ds_ord", "alias"]).reset_index(drop=True)
    return out


def mm_rect(x: float, y: float, w: float, h: float, w_mm: float, h_mm: float) -> list[float]:
    return [x / w_mm, y / h_mm, w / w_mm, h / h_mm]


def main() -> None:
    df = load_cases()
    cat_df = summarize_categories(df)

    w_mm, h_mm = 174.0, 108.0
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), facecolor="white")

    ax_a = fig.add_axes(mm_rect(15.5, 11.0, 71.5, 86.0, w_mm, h_mm))
    cax = fig.add_axes(mm_rect(43.5, 100.0, 38.5, 2.5, w_mm, h_mm))
    ax_b = fig.add_axes(mm_rect(111.5, 11.0, 55.5, 86.0, w_mm, h_mm))

    fig.text(2.0 / w_mm, 106.2 / h_mm, "a", ha="left", va="top", fontsize=11.0, fontweight="bold", color=INK)
    fig.text(90.5 / w_mm, 106.2 / h_mm, "b", ha="left", va="top", fontsize=11.0, fontweight="bold", color=INK)

    # Panel a: 2D weighted binned density and geometric law contours
    x_edges = np.linspace(0.0, 1.0, 51)
    y_edges = np.linspace(-0.5, 1.0, 61)
    xv = np.clip(df["expansion"].to_numpy(dtype=float), 0.0, 1.0)
    yv = np.clip(df["density_margin"].to_numpy(dtype=float), -0.5, 1.0)
    wv = df["w"].to_numpy(dtype=float)

    hist, _, _ = np.histogram2d(xv, yv, bins=[x_edges, y_edges], weights=wv, density=True)
    pos = hist[hist > 0]
    vmax = float(pos.max())
    vmin = max(float(pos.min()), vmax / 1e3)
    if vmin >= vmax:
        vmin = vmax / 10.0

    cmap = LinearSegmentedColormap.from_list(
        "ed1_seq", ["#EEF3F6", "#A9C8D5", BLUE, INK], N=256
    )
    cmap.set_under("#EEF3F6")
    norm = LogNorm(vmin=vmin, vmax=vmax)
    hist_plot = np.where(hist > 0, hist, np.nan)

    mesh = ax_a.pcolormesh(
        x_edges,
        y_edges,
        hist_plot.T,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors="none",
        antialiased=False,
        zorder=1,
    )

    ax_a.axhline(0.0, color=INK, lw=0.9, ls="-", zorder=2)

    xs_curve = np.linspace(1e-3, 1.0, 500)
    for level in (10, 30, 60):
        ys_curve = (level / 200.0) / xs_curve
        mask = (ys_curve >= -0.5) & (ys_curve <= 1.0)
        ax_a.plot(xs_curve[mask], ys_curve[mask], color=TEAL, lw=0.85, ls="--", zorder=3)
        y_lbl = (level / 200.0) / 0.835 + 0.014
        ax_a.text(0.985, y_lbl, f"+{level} pp", color=TEAL, fontsize=8.0, ha="right", va="bottom", zorder=4)

    for level in (-10, -30, -60):
        ys_curve = (level / 200.0) / xs_curve
        mask = (ys_curve >= -0.5) & (ys_curve <= 1.0)
        ax_a.plot(xs_curve[mask], ys_curve[mask], color=RED, lw=0.85, ls="-.", zorder=3)
        y_lbl = (level / 200.0) / 0.835 - 0.014
        ax_a.text(
            0.985,
            y_lbl,
            f"\u2212{abs(level)} pp",
            color=RED,
            fontsize=8.0,
            ha="right",
            va="top",
            zorder=4,
        )

    ax_a.text(
        0.98,
        0.96,
        "\u0394Dice = 200 e m (pp)",
        color=INK,
        fontsize=8.0,
        ha="right",
        va="top",
        zorder=4,
    )

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.5, 1.0)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_yticklabels(["\u22120.5", "\u22120.25", "0.0", "0.25", "0.5", "0.75", "1.0"])
    ax_a.set_xlabel("Expansion, e = s / (g + q)", fontsize=9.0, labelpad=4.0)
    ax_a.set_ylabel("Density margin, m", fontsize=9.0, labelpad=4.0)
    ax_a.tick_params(axis="both", labelsize=8.0, length=3.0, width=0.8, pad=2.5)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.6)
    exps = list(range(int(np.ceil(np.log10(vmin))), int(np.floor(np.log10(vmax))) + 1))
    if len(exps) >= 2:
        if len(exps) > 4:
            step = int(np.ceil(len(exps) / 4))
            exps = exps[::step]
        ticks = [10.0**e for e in exps]
        tick_labels = [f"{int(t)}" if t >= 1 else f"{t:g}" for t in ticks]
    else:
        ticks = [vmin, vmax]
        tick_labels = [f"{vmin:.2g}", f"{vmax:.2g}"]
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_minor_locator(NullLocator())
    cb.set_ticks(ticks)
    cb.set_ticklabels(tick_labels)
    cax.tick_params(axis="x", labelsize=8.0, length=2.5, width=0.6, pad=1.5)
    fig.text(
        15.5 / w_mm,
        101.25 / h_mm,
        "Weighted density",
        ha="left",
        va="center",
        fontsize=8.0,
        color=INK,
    )

    # Panel b: Category-wise weighted mean absolute change
    mv = cat_df.loc[cat_df["dataset"] == "mvtec_ad"].reset_index(drop=True)
    vi = cat_df.loc[cat_df["dataset"] == "visa"].reset_index(drop=True)
    other = cat_df.loc[~cat_df["dataset"].isin(["mvtec_ad", "visa"])].reset_index(drop=True)

    gap = 1.1
    y_mv = np.arange(len(mv), dtype=float)
    y_vi = (len(mv) + gap) + np.arange(len(vi), dtype=float)
    y_other = (len(mv) + gap + len(vi) + (gap if len(other) else 0.0)) + np.arange(len(other), dtype=float)

    ordered = pd.concat([mv, vi, other], ignore_index=True)
    ys = np.concatenate([y_mv, y_vi, y_other])

    all_vals = ordered["mean_all"].to_numpy(dtype=float)
    excl_vals = ordered["mean_excl"].to_numpy(dtype=float)
    max_x = float(np.nanmax(np.concatenate([all_vals, excl_vals])))
    xlim_hi = max_x * 1.08 if max_x > 0 else 1.0

    for y_pos, va, ve in zip(ys, all_vals, excl_vals):
        hi = va if np.isnan(ve) else max(va, ve)
        ax_b.plot([0.0, hi], [y_pos, y_pos], color=LIGHT, lw=0.6, ls="-", zorder=1)
        if not np.isnan(ve):
            ax_b.plot([ve, va], [y_pos, y_pos], color=GRAY, lw=1.35, ls="-", zorder=2)

    ax_b.scatter(
        all_vals,
        ys,
        s=26,
        marker="o",
        facecolor=BLUE,
        edgecolor="none",
        zorder=3,
        label="All cases",
    )
    valid_e = ~np.isnan(excl_vals)
    ax_b.scatter(
        excl_vals[valid_e],
        ys[valid_e],
        s=21,
        marker="D",
        facecolor="white",
        edgecolor=RED,
        linewidths=1.15,
        zorder=4,
        label="No topology flags",
    )

    if len(mv) > 0 and len(vi) > 0:
        y_sep = 0.5 * (y_mv[-1] + y_vi[0])
        ax_b.axhline(y_sep, color=LIGHT, lw=0.8, ls="-", zorder=1)

    ax_b.set_xlim(0.0, xlim_hi)
    ax_b.set_ylim(ys[-1] + 0.65, ys[0] - 0.65)
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
    ax_b.xaxis.grid(True, color=LIGHT, lw=0.45, ls="--", alpha=0.8, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(ordered["alias"].tolist())
    ax_b.set_xlabel("Weighted mean |\u0394Dice| (pp)", fontsize=9.0, labelpad=4.0)
    ax_b.tick_params(axis="x", labelsize=8.0, length=3.0, width=0.8, pad=2.5)
    ax_b.tick_params(axis="y", labelsize=8.0, length=0.0, pad=3.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    btrans = blended_transform_factory(ax_b.transAxes, ax_b.transData)
    for y_grp, grp_label in ((y_mv, "MVTec AD"), (y_vi, "VisA")):
        if len(y_grp) == 0:
            continue
        ax_b.plot(
            [1.028, 1.028],
            [y_grp[0] - 0.25, y_grp[-1] + 0.25],
            transform=btrans,
            color=GRAY,
            lw=0.85,
            clip_on=False,
        )
        ax_b.text(
            1.072,
            float(np.mean(y_grp)),
            grp_label,
            transform=btrans,
            rotation=-90,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
            clip_on=False,
        )

    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.022),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0.0,
        borderpad=0.0,
    )

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ed1.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
