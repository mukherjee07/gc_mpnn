#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 4 (Comments 3.2, 3.3 and 3.10): held-out test R2 of every descriptor
set for all six gases, with the corrected N2 critical pressure.

Style of the poster version of the figure (Figures/2/Figure2.ipynb, cell 2, Figure_4_poster.pdf):
its rcParams, default (tab10) colour cycle, bar edges, error-bar style, grid, reference line, and
the descriptors of each set in its legend label, and the legend above the axes in two columns. The
figure is wider than the poster's, so that the axes span the full text width.
Changes in content:
  - every set is shown for all six gases, and each mean is over the same six gases;
  - Thermodynamic, Thermo + Kinetic and Full use the corrected N2 Pc (33.98 bar);
  - d only and d + Pc (its own searches) are added next to the six sets, in the next two
    colours of the same cycle, with the bar width scaled so that each group keeps its width;
  - every bar is the mean of five runs (seed 42 + seeds 1-4, summarize_seeds_sets.py
    and summary_d_pc), with the run-to-run standard deviation;
  - the axis labels say held-out test R2 and held-out gas (Comment 3.10), and the y-range
    includes the error bars.
The error bars on the Mean group are the standard deviation across the six gases.

Usage:  python plot_fig4.py --results <revision_results folder>
"""

import argparse
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
GAS_TEX = {'He': 'He', 'H2': r'H$_2$', 'N2': r'N$_2$', 'O2': r'O$_2$',
           'CH4': r'CH$_4$', 'CO2': r'CO$_2$'}
# experiment in descriptor_sets_5run.csv or gas_input in d_pc_logo.csv -> legend label, colour
# legend label; colours are the default cycle of the original notebook (C0-C5), then C6, C7
SETS = {   # labels as in the poster version (descriptor_map of cell 2)
    'Thermodynamic':      r'Thermodynamic ($T_c$, $P_c$, $\omega$, '
                          r'$\sigma_{\mathrm{LJ}}$, $\epsilon_{\mathrm{LJ}}$)',
    'Kinetic':            r'Kinetic ($d$, $V_d$)',
    'Thermo_and_Kinetic': r'Thermo + Kinetic',
    'Electrostatics':     r'Electrostatics ($|q|$, $\alpha$)',
    'Full':               r'All above',
    'OneHot':             r'One Hot Encoder',
    'd only':             r'$d$ only',
    'd + Pc':             r'$d$ + $P_c$',
}
D_PC = ['d only', 'd + Pc']


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--out', default=None, help='default: <results>/figures/Figure_4_revised')
    p.add_argument('--width', type=float, default=21.0, help='figure width in inches (default 21)')
    p.add_argument('--height', type=float, default=8.0, help='height of the axes area in inches (default 8; the legend adds to it)')
    a = p.parse_args()
    out = a.out or os.path.join(a.results, 'figures', 'Figure_4_revised')

    sets = pd.read_csv(os.path.join(a.results, 'summary_seeds_sets', 'descriptor_sets_5run.csv'))
    dpc = pd.read_csv(os.path.join(a.results, 'summary_d_pc', 'd_pc_logo.csv'))
    r2, sd = pd.DataFrame(index=GASES), {}
    for key in SETS:
        f = (dpc[dpc.gas_input == key] if key in D_PC else sets[sets.experiment == key]).set_index('test_gas').loc[GASES]
        assert (f.n_runs == 5).all(), key
        r2[key] = f.r2_mean.to_numpy()
        sd[key] = f.r2_sd.to_numpy()
    print(r2.round(3))
    print('means:', r2.mean().round(3).to_dict())

    # rcParams of the poster version (Figures/2/Figure2.ipynb, cell 2), with the default sans-serif
    # text font under usetex, as in Figure_4_poster.pdf; the label, tick and legend sizes are larger than
    # the poster's (36, 30, 28 and 25 pt), at the authors' request, and the legend title matches its labels
    mpl.rcParams.update({
        'text.usetex': True,
        'axes.labelsize': 56, 'axes.titlesize': 28,
        'xtick.labelsize': 48, 'ytick.labelsize': 48,
        'legend.fontsize': 48, 'legend.title_fontsize': 48,
        'axes.linewidth': 2, 'xtick.major.width': 2.0, 'ytick.major.width': 2.0,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'savefig.dpi': 1600,
    })
    # wider than the poster's 12 x 10 in, so that the axes span the full text width (legend above)
    fig, ax = plt.subplots(figsize=(a.width, a.height))
    x = np.arange(len(GASES) + 1)
    n = len(SETS)
    w = 0.115 * 6 / n         # the poster's 0.115 for six sets, so each group keeps its width
    lows, highs = [], []
    err_kw = {'elinewidth': 1.8, 'ecolor': 'black', 'capsize': 4, 'capthick': 1.8}
    for i, (key, label) in enumerate(SETS.items()):
        vals = np.r_[r2[key].mean(), r2[key].to_numpy()]
        errs = np.r_[r2[key].std(ddof=1),    # Mean group: spread across the six gases
                     sd[key]]                # each gas: run-to-run spread
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, vals, width=w, label=label, edgecolor='black',
               linewidth=2.0, yerr=errs, error_kw=err_kw)
        lows.append(np.nanmin(vals - errs))
        highs.append(np.nanmax(vals + errs))

    ax.axhline(1.0, linestyle='--', linewidth=2.5, color='black')
    ax.set_xticks(x)
    ax.set_xticklabels(['Mean'] + [GAS_TEX[g] for g in GASES])
    ax.set_ylabel(r'Held-out test $R^2$')
    ax.set_xlabel('Held-out gas', labelpad=24)
    # the original limits (min(-0.35, lowest bar - 0.05) to 1.08), extended to the error bars
    ax.set_ylim(min(-0.35, min(lows) - 0.05), max(1.08, max(highs) + 0.02))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))   # the poster's ticks (0.0, 0.5, 1.0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.grid(axis='x', linestyle='--', linewidth=1.5, alpha=0.8)
    # legend centred above the axes in two columns (4 rows for 8 sets); with the long Thermodynamic label,
    # two columns allow larger text than three within the width of the axes
    leg = ax.legend(title='Descriptor Set', loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2,
                    frameon=False, fontsize=48, title_fontsize=48, columnspacing=2.0,
                    handletextpad=0.6, handlelength=1.4, borderaxespad=0.0)
    leg.set_in_layout(False)   # the axes keep the figure size; the saved bbox grows to hold the legend
    plt.tight_layout()
    fig.savefig(f'{out}.pdf', bbox_inches='tight', bbox_extra_artists=[leg], facecolor='white')
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight', bbox_extra_artists=[leg], facecolor='white')
    print(f'axes {ax.get_position().height * fig.get_figheight():.2f} x {ax.get_position().width * fig.get_figwidth():.2f} in (poster: 3.87 x 9.28)')
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
