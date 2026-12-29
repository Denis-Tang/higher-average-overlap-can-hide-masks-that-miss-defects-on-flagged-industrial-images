# Figure design and implementation by Gemini Neon. Validated locally.
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / 'output/tables'
FIG = ROOT / 'figures'
DATA = ROOT / 'data'

INK = '#192F42'
BLUE = '#216782'
RED = '#BB4D31'
TEAL = '#087A70'
TEAL_FILL = '#B5D7D4'
GRAY = '#586879'
LIGHT = '#C4CFD6'

ROWS = [
    ('cat', 'mvtec_ad/bottle', 'Bottle'),
    ('cat', 'mvtec_ad/capsule', 'Capsule'),
    ('cat', 'mvtec_ad/carpet', 'Carpet'),
    ('cat', 'mvtec_ad/screw', 'Screw'),
    ('cat', 'visa/candle', 'Candle'),
    ('cat', 'visa/capsules', 'Capsules'),
    ('cat', 'visa/cashew', 'Cashew'),
    ('cat', 'visa/pcb1', 'PCB1'),
    ('domain', 'mvtec_ad', 'MVTec AD'),
    ('domain', 'visa', 'VisA'),
    ('all', 'all', 'Overall'),
]

Y = np.array([11.4, 10.4, 9.4, 8.4, 6.95, 5.95, 4.95, 3.95, 2.1, 1.1, 0.0])


def fmt_signed(val: float) -> str:
    return f'{val:+.1f}'.replace('-', '\u2212')


def tick_step(span: float) -> int:
    return 5 if span > 14.0 else (2 if span > 6.0 else 1)


def main() -> None:
    df = pd.read_csv(TAB / 'gate_summary.csv')
    df = df[
        df['scheme'].isin(['observed', 'integrated'])
        & df['scope'].isin(['cat', 'domain', 'all'])
    ]
    cols = ['common_signed', 'entry_signed', 'total']
    key = df.set_index(['scheme', 'scope', 'name'])[cols]
    if key.index.duplicated().any():
        raise ValueError('Duplicate (scheme, scope, name) rows in gate_summary.csv')

    int_df = pd.DataFrame(
        [key.loc[('integrated', s, n)] for s, n, _ in ROWS]
    ).reset_index(drop=True)
    obs_df = pd.DataFrame(
        [key.loc[('observed', s, n)] for s, n, _ in ROWS]
    ).reset_index(drop=True)

    plt.rcParams.update({
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans'],
        'mathtext.fontset': 'dejavusans',
        'axes.unicode_minus': True,
        'text.usetex': False,
        'font.size': 8.5,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'legend.fontsize': 8.5,
        'axes.edgecolor': GRAY,
        'axes.linewidth': 0.75,
        'xtick.color': INK,
        'ytick.color': INK,
        'text.color': INK,
    })

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(174 / 25.4, 100 / 25.4),
        sharey=True,
        gridspec_kw={'width_ratios': [1.48, 1.0], 'wspace': 0.14},
    )
    fig.subplots_adjust(left=0.165, right=0.975, top=0.845, bottom=0.145)

    bar_h = 0.27
    bar_off = 0.165

    for y, (_, row) in zip(Y, int_df.iterrows()):
        c = float(row['common_signed'])
        e = float(row['entry_signed'])
        t = float(row['total'])
        y_up = y + bar_off
        y_lo = y - bar_off
        if abs(c) > 1e-9:
            ax_a.barh(
                y_up, c, left=0.0, height=bar_h,
                color=RED, edgecolor='none', zorder=3,
            )
        ax_a.plot(
            [c, c], [y_up, y_lo],
            color=GRAY, lw=0.75, solid_capstyle='butt', zorder=2.5,
        )
        if abs(e) > 1e-9:
            ax_a.barh(
                y_lo, e, left=c, height=bar_h,
                facecolor=TEAL_FILL, edgecolor=TEAL, linewidth=0.9, zorder=3,
            )
        ax_a.plot(
            t, y_lo, marker='D', markersize=4.8,
            markerfacecolor=INK, markeredgecolor='white', markeredgewidth=0.65,
            linestyle='none', zorder=5,
        )

    for y, v_obs, v_int in zip(Y, obs_df['total'].astype(float), int_df['total'].astype(float)):
        ax_b.plot(
            [v_obs, v_int], [y, y],
            color=GRAY, lw=1.35, solid_capstyle='round', zorder=3,
        )
        ax_b.plot(
            v_obs, y, marker='o', markersize=5.4,
            markerfacecolor='white', markeredgecolor=BLUE, markeredgewidth=1.35,
            linestyle='none', zorder=4,
        )
        ax_b.plot(
            v_int, y, marker='D', markersize=4.8,
            markerfacecolor=INK, markeredgecolor='white', markeredgewidth=0.65,
            linestyle='none', zorder=5,
        )

    lo_a = min(0.0, float(int_df['common_signed'].min()), float(int_df['total'].min()))
    hi_a = max(0.0, float(int_df['common_signed'].max()), float(int_df['total'].max()))
    span_a = max(hi_a - lo_a, 1.0)
    xmin_a = lo_a - max(1.2, 0.07 * span_a)
    xmax_a = hi_a + max(1.2, 0.07 * span_a)
    sum_max_a = max(
        0.0,
        float(int_df.iloc[8:]['common_signed'].max()),
        float(int_df.iloc[8:]['total'].max()),
    )
    xmax_a = max(xmax_a, sum_max_a + 0.26 * span_a)

    lo_b = min(0.0, float(obs_df['total'].min()), float(int_df['total'].min()))
    hi_b = max(0.0, float(obs_df['total'].max()), float(int_df['total'].max()))
    span_b = max(hi_b - lo_b, 1.0)
    xmin_b = lo_b - max(1.2, 0.09 * span_b)
    xmax_b = hi_b + max(1.2, 0.09 * span_b)

    ax_a.set_xlim(xmin_a, xmax_a)
    ax_b.set_xlim(xmin_b, xmax_b)
    ax_a.set_ylim(-0.65, 12.05)

    for ax, x_lo, x_hi in ((ax_a, xmin_a, xmax_a), (ax_b, xmin_b, xmax_b)):
        ax.xaxis.set_major_locator(MultipleLocator(tick_step(x_hi - x_lo)))
        ax.grid(axis='x', color=LIGHT, alpha=0.55, lw=0.55, ls='--', zorder=0)
        for y in Y:
            ax.axhline(y, color=LIGHT, alpha=0.35, lw=0.5, zorder=0)
        ax.axhline(3.025, color=LIGHT, lw=0.85, zorder=1)
        ax.axvline(0.0, color=INK, lw=0.85, zorder=1.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x', direction='out', length=3.0, width=0.75, pad=3.0)

    ax_a.set_yticks(Y)
    ax_a.set_yticklabels([lbl for _, _, lbl in ROWS])
    ax_a.tick_params(axis='y', length=0, pad=5.0)
    ax_a.get_yticklabels()[-1].set_fontweight('bold')
    ax_b.tick_params(axis='y', left=False, labelleft=False)

    x_annot = xmax_a - 0.015 * (xmax_a - xmin_a)
    for idx_row in (8, 9, 10):
        t_val = float(int_df.iloc[idx_row]['total'])
        ax_a.text(
            x_annot,
            Y[idx_row],
            f'Net {fmt_signed(t_val)}',
            ha='right',
            va='center',
            fontsize=8.0,
            fontweight='bold' if idx_row == 10 else 'normal',
            color=INK,
            zorder=6,
        )

    trans = blended_transform_factory(fig.transFigure, ax_a.transData)
    x_brk = 11.2 / 174.0
    x_lbl = 7.4 / 174.0
    for y_lo, y_hi, grp_lbl in ((Y[3] - 0.30, Y[0] + 0.30, 'MVTec AD'), (Y[7] - 0.30, Y[4] + 0.30, 'VisA')):
        ax_a.plot(
            [x_brk, x_brk], [y_lo, y_hi],
            transform=trans, color=LIGHT, lw=1.0, clip_on=False,
        )
        ax_a.text(
            x_lbl, 0.5 * (y_lo + y_hi), grp_lbl,
            transform=trans, rotation=90, ha='center', va='center',
            fontsize=8.0, color=GRAY, clip_on=False,
        )

    ax_a.set_xlabel('Integrated \u0394Dice decomposition (pp)', labelpad=4.5)
    ax_b.set_xlabel('Net \u0394Dice (pp)', labelpad=4.5)

    handles_a = [
        Patch(facecolor=RED, edgecolor='none', label='Joint alarms'),
        Patch(facecolor=TEAL_FILL, edgecolor=TEAL, linewidth=0.9, label='New alarms'),
        Line2D(
            [0], [0], marker='D', color='none', markerfacecolor=INK,
            markeredgecolor='white', markeredgewidth=0.65, markersize=5.0, label='Net',
        ),
    ]
    ax_a.legend(
        handles=handles_a,
        loc='lower left',
        bbox_to_anchor=(-0.015, 1.025),
        ncol=3,
        frameon=False,
        handlelength=1.15,
        handletextpad=0.45,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    handles_b = [
        Line2D(
            [0], [0], marker='o', color='none', markerfacecolor='white',
            markeredgecolor=BLUE, markeredgewidth=1.35, markersize=5.4, label='Observed',
        ),
        Line2D(
            [0], [0], marker='D', color='none', markerfacecolor=INK,
            markeredgecolor='white', markeredgewidth=0.65, markersize=4.8, label='Integrated',
        ),
    ]
    ax_b.legend(
        handles=handles_b,
        loc='lower left',
        bbox_to_anchor=(-0.015, 1.025),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.45,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    fig.text(0.018, 0.960, 'a', fontsize=11.0, fontweight='bold', color=INK, ha='left', va='top')
    pos_b = ax_b.get_position()
    fig.text(pos_b.x0 - 0.024, 0.960, 'b', fontsize=11.0, fontweight='bold', color=INK, ha='left', va='top')

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / 'entry.pdf', dpi=450)
    plt.close(fig)


if __name__ == '__main__':
    main()
