# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

W_MM, H_MM = 174.0, 140.0

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "text.usetex": False,
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def add_ax_mm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, y / H_MM, w / W_MM, h / H_MM])


def format_cat(raw):
    s = str(raw).strip()
    if "/" in s:
        ds, name = s.split("/", 1)
        ds_lbl = {"mvtec_ad": "MVTec", "mvtec": "MVTec", "visa": "VisA"}.get(ds.lower(), ds)
        return f"{ds_lbl}: {name.replace('_', ' ')}"
    return s.replace("_", " ")


def box_pts_dist(u0, u1, v0, v1, pts_u, pts_v):
    dx = np.maximum(0.0, np.maximum(u0 - pts_u, pts_u - u1))
    dy = np.maximum(0.0, np.maximum(v0 - pts_v, pts_v - v1))
    return float(np.hypot(dx, dy).min())


def box_box_dist(a, b):
    dx = max(0.0, max(a[0] - b[1], b[0] - a[1]))
    dy = max(0.0, max(a[2] - b[3], b[2] - a[3]))
    return float(np.hypot(dx, dy))


def place_curve_label(u_anchor, v_anchor, pts_u, pts_v, u_vline, v_hline, placed, prefer):
    hw, hh = 0.082, 0.032
    if prefer == "right":
        du_list = [0.12, 0.16, 0.21, -0.13, -0.18]
        dv_list = [0.05, 0.08, 0.02, 0.11, -0.05, -0.09]
    elif prefer == "left":
        du_list = [-0.13, -0.18, -0.23, 0.13, 0.18]
        dv_list = [-0.06, -0.10, -0.02, -0.14, 0.05, 0.09]
    else:
        du_list = [0.13, -0.13, 0.19, -0.19, 0.25, -0.25]
        dv_list = [0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15]

    best = None
    for du in du_list:
        for dv in dv_list:
            uc, vc = u_anchor + du, v_anchor + dv
            u0, u1, v0, v1 = uc - hw, uc + hw, vc - hh, vc + hh
            if u0 < 0.02 or u1 > 0.98 or v0 < 0.03 or v1 > 0.96:
                continue
            d_v = max(0.0, max(u0 - u_vline, u_vline - u1))
            if d_v < 0.018:
                continue
            d_h = max(0.0, max(v0 - v_hline, v_hline - v1))
            d_c = box_pts_dist(u0, u1, v0, v1, pts_u, pts_v)
            d_p = min((box_box_dist((u0, u1, v0, v1), b) for b in placed), default=1.0)
            if d_p < 0.015:
                continue
            clr = min(d_c, d_h * 1.2, d_p, 0.09)
            score = clr - 0.16 * float(np.hypot(du, dv))
            if best is None or score > best[0]:
                best = (score, uc, vc, (u0, u1, v0, v1))
    _, uc, vc, box = best
    placed.append(box)
    return uc, vc


def main():
    curve = pd.read_csv(TAB / "hidden_curve.csv").sort_values("count").reset_index(drop=True)
    cats = pd.read_csv(TAB / "hidden_categories.csv", dtype={"cat": str})
    cats["cat"] = cats["cat"].str.strip()
    lim = pd.read_csv(TAB / "hidden_limits.csv", dtype={"bound": str})
    lim["bound"] = lim["bound"].str.strip()
    lim = lim.set_index("bound")
    counts = pd.read_csv(TAB / "limit_counts.csv", dtype={"target": str, "measure": str})
    counts["target"] = counts["target"].str.strip()
    counts["measure"] = counts["measure"].str.strip()
    cnt_map = {(r.target, r.measure): float(r.below) for r in counts.itertuples(index=False)}

    k_obs = int(cats["count"].sum())
    total_n = int(curve["count"].max())
    k_vals = curve["count"].to_numpy(dtype=float)
    y_curves = {k: curve[k].to_numpy(dtype=float) * 100.0 for k in ("alarm", "chain", "size")}
    k_row = curve.loc[curve["count"] == k_obs].iloc[0]
    y_kobs = {k: float(k_row[k]) * 100.0 for k in ("alarm", "chain", "size")}

    styles = {
        "alarm": dict(label="Alarms only ($S$)", color=GRAY, ls="--", lw=1.45,
                      marker="s", mfc="white", mec=GRAY, mew=1.25, ms=4.8),
        "chain": dict(label=r"Size within banks ($\bar{B}$)", color=BLUE, ls="-.", lw=1.55,
                      marker="^", mfc=BLUE, mec="white", mew=0.6, ms=5.8),
        "size": dict(label=r"One size across banks ($B_{\mathrm{size}}$)", color=TEAL, ls="-", lw=1.75,
                     marker="o", mfc=TEAL, mec="white", mew=0.6, ms=5.2),
        "sharp": dict(label=r"Same-location ($B_*$)", color=RED, ls="-", lw=1.65,
                      marker="D", mfc=RED, mec="white", mew=0.6, ms=4.9),
        "observed": dict(label="Observed", color=INK),
    }

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    # Panel a: pooled upper-bound curves
    ax_a = add_ax_mm(fig, 14.0, 66.0, 62.0, 60.5)
    ref_23 = 200.0 / 3.0
    ax_a.axhline(ref_23, color=LIGHT, ls=":", lw=1.0, zorder=1)
    ax_a.axvline(k_obs, color=GRAY, ls="--", lw=0.85, alpha=0.75, zorder=1)

    for key in ("alarm", "chain", "size"):
        st = styles[key]
        ax_a.plot(k_vals, y_curves[key], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=3)
        ax_a.plot(k_obs, y_kobs[key], marker=st["marker"], mfc=st["mfc"], mec=st["mec"],
                  mew=st["mew"], ms=st["ms"] + 0.4, ls="none", zorder=5)

    step = max(1, len(k_vals) // 260)
    pts_u = np.concatenate([k_vals[::step] / total_n] * 3)
    pts_v = np.concatenate([y_curves[k][::step] / 100.0 for k in ("alarm", "chain", "size")])
    placed = []
    for key, pref in (("alarm", "right"), ("size", "left"), ("chain", "either")):
        uc, vc = place_curve_label(
            k_obs / total_n, y_kobs[key] / 100.0, pts_u, pts_v,
            k_obs / total_n, ref_23 / 100.0, placed, pref
        )
        col = styles[key]["color"]
        ax_a.annotate(
            f"{y_kobs[key]:.1f}%",
            xy=(k_obs, y_kobs[key]),
            xytext=(uc * total_n, vc * 100.0),
            ha="center", va="center", fontsize=8.0, color=col,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.84),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1.5, shrinkB=3.5, alpha=0.8),
            zorder=6,
        )

    best_23 = None
    for u_c, ha in ((0.055, "left"), (0.945, "right")):
        for dv, va in ((0.032, "bottom"), (-0.032, "top")):
            v_c = ref_23 / 100.0 + dv
            d = box_pts_dist(u_c - 0.04, u_c + 0.04, v_c - 0.025, v_c + 0.025, pts_u, pts_v)
            d_p = min((box_box_dist((u_c - 0.04, u_c + 0.04, v_c - 0.025, v_c + 0.025), b) for b in placed), default=1.0)
            sc = min(d, d_p)
            if best_23 is None or sc > best_23[0]:
                best_23 = (sc, u_c, v_c, ha, va)
    _, u23, v23, ha23, va23 = best_23
    ax_a.text(u23 * total_n, v23 * 100.0, "2/3", ha=ha23, va=va23, fontsize=8.0, color=GRAY, zorder=4)
    ax_a.text(k_obs, 102.5, rf"$K = {k_obs}$", ha="center", va="bottom",
              fontsize=8.0, color=GRAY, clip_on=False)

    ax_a.set_xlim(0, total_n * 1.01)
    ax_a.set_ylim(0, 101.5)
    ax_a.set_xticks(list(range(0, total_n + 1, 300)))
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel(r"Defective images, $K$", labelpad=3.5)
    ax_a.set_ylabel("Dice upper bound (%)", labelpad=3.5)

    # Panel b: per-category bounds and category-equal Macro
    ax_b = add_ax_mm(fig, 110.0, 66.0, 49.5, 60.5)
    n_cat = len(cats)
    y_pos = np.append(np.arange(n_cat, dtype=float), n_cat + 0.45)
    cat_labels = [format_cat(c) for c in cats["cat"]] + ["Macro"]
    right_labels = [f"{int(r.count)}/{int(r.n)}" for r in cats.itertuples(index=False)] + [f"{n_cat} cats"]

    b_vals = {
        k: np.append(cats[k].to_numpy(dtype=float) * 100.0, float(lim.loc[k, "macro"]) * 100.0)
        for k in ("alarm", "chain", "size")
    }

    for gx in (25, 50, 75, 100):
        ax_b.axvline(gx, color=LIGHT, lw=0.5, alpha=0.5, zorder=0)
    ax_b.axvline(ref_23, color=LIGHT, ls=":", lw=0.95, zorder=1)
    ax_b.axhline(n_cat - 0.3, color=LIGHT, lw=0.85, zorder=1)

    for i, yp in enumerate(y_pos):
        is_macro = i == n_cat
        ax_b.axhline(yp, color=LIGHT, lw=0.45, alpha=0.45, zorder=0)
        ax_b.plot([b_vals["size"][i], b_vals["chain"][i]], [yp, yp],
                  color=BLUE, lw=2.0 if is_macro else 1.5, zorder=2)
        ax_b.plot([b_vals["chain"][i], b_vals["alarm"][i]], [yp, yp],
                  color=GRAY, lw=1.6 if is_macro else 1.15, alpha=0.75, zorder=2)
        for key, z in (("alarm", 3), ("chain", 4), ("size", 5)):
            st = styles[key]
            ax_b.plot(b_vals[key][i], yp, marker=st["marker"], mfc=st["mfc"], mec=st["mec"],
                      mew=st["mew"], ms=st["ms"] + (0.7 if is_macro else 0.0), ls="none", zorder=z)
        ax_b.text(1.265, yp, right_labels[i], transform=ax_b.get_yaxis_transform(),
                  ha="right", va="center", fontsize=8.0, color=INK if is_macro else GRAY,
                  fontweight="bold" if is_macro else "normal", clip_on=False)

    ax_b.text(1.265, 1.02, "Def./n", transform=ax_b.transAxes, ha="right", va="bottom",
              fontsize=8.0, color=GRAY, clip_on=False)
    ax_b.set_xlim(0, 101.5)
    ax_b.set_ylim(y_pos[-1] + 0.65, -0.6)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(cat_labels)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.set_xlabel("Dice upper bound (%)", labelpad=3.5)

    # Shared top legend for panels a and b
    leg_handles = [
        Line2D([0], [0], color=styles[k]["color"], ls=styles[k]["ls"], lw=styles[k]["lw"],
               marker=styles[k]["marker"], mfc=styles[k]["mfc"], mec=styles[k]["mec"],
               mew=styles[k]["mew"], ms=styles[k]["ms"], label=styles[k]["label"])
        for k in ("alarm", "chain", "size")
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 138.6 / H_MM),
               ncol=3, frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.6,
               handletextpad=0.55)

    # Panel c: counts of real defective images below illustrative Dice targets
    targets = ["1/2", "2/3", "4/5"]
    measures = ["alarm", "chain", "size", "sharp", "observed"]
    c_ypos = [0.0, 1.0, 2.0, 3.0, 4.2]
    c_labels = [styles[m]["label"] for m in measures]
    c_left, c_y, c_w, c_h, c_gap = 49.0, 13.5, 36.5, 33.0, 6.25
    c_xmax = k_obs * 1.28
    c_xticks = [0, round(k_obs / 2), k_obs]

    for j, tgt in enumerate(targets):
        ax_c = add_ax_mm(fig, c_left + j * (c_w + c_gap), c_y, c_w, c_h)
        ax_c.axvline(k_obs, color=LIGHT, ls="--", lw=0.85, zorder=1)
        ax_c.axhline(3.6, color=LIGHT, lw=0.75, ls="-", zorder=1)
        for yp, m in zip(c_ypos, measures):
            val = cnt_map[(tgt, m)]
            ax_c.axhline(yp, color=LIGHT, lw=0.4, alpha=0.4, zorder=0)
            if m == "observed":
                ax_c.barh(yp, val, height=0.38, color=INK, alpha=0.9, edgecolor="none", zorder=3)
            else:
                st = styles[m]
                ax_c.plot([0.0, val], [yp, yp], color=st["color"], lw=st["lw"], zorder=2)
                ax_c.plot(val, yp, marker=st["marker"], mfc=st["mfc"], mec=st["mec"],
                          mew=st["mew"], ms=st["ms"], ls="none", zorder=4, clip_on=False)
            ax_c.text(val + k_obs * 0.042, yp, f"{int(round(val))}", ha="left", va="center",
                      fontsize=8.0, color=INK if m == "observed" else styles[m]["color"],
                      fontweight="bold" if m == "observed" else "normal", clip_on=False)

        ax_c.set_xlim(0, c_xmax)
        ax_c.set_ylim(4.85, -0.65)
        ax_c.set_xticks(c_xticks)
        ax_c.set_yticks(c_ypos)
        ax_c.tick_params(axis="y", length=0, pad=4)
        if j == 0:
            ax_c.set_yticklabels(c_labels)
            ax_c.get_yticklabels()[-1].set_fontweight("bold")
        else:
            ax_c.tick_params(axis="y", labelleft=False)
        ax_c.set_title(f"Target {tgt}", fontsize=8.5, color=INK, pad=4.0)

    c_mid_x = (c_left + (3 * c_w + 2 * c_gap) / 2.0) / W_MM
    fig.text(c_mid_x, 5.2 / H_MM, f"Defective images below target (of {k_obs})",
             ha="center", va="bottom", fontsize=9.0, color=INK)

    # External lowercase bold panel labels
    for lbl, x_mm, y_mm in (("a", 2.5, 128.0), ("b", 81.5, 128.0), ("c", 2.5, 49.5)):
        fig.text(x_mm / W_MM, y_mm / H_MM, lbl, fontsize=11.0, fontweight="bold",
                 color=INK, ha="left", va="bottom")

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5.pdf", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    main()
