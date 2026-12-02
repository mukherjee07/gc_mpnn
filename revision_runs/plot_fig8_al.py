#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 8 (Comment 3.8): test R2 against the number of acquired target-gas
samples, for random sampling, deep-ensemble and evidential selection.

Drawn in the style of the original figure (Figures/8/Figure_8.ipynb: gas colours,
line style and marker per strategy, x axis spaced 0, 5, 10, 20, 40, 80). New in the
revision:
  - every point is the mean over five paired seeds on the fixed test subset, with its
    95% t-interval as an error bar;
  - N = 0 is the Kinetic LOGO model scored on the same subset, shared by all three
    strategies;
  - an open (white) symbol marks an ensemble or evidential point whose paired difference
    from random sampling has a 95% CI that excludes zero.
The CO2 panel has a lower y limit, since its N = 0 point (0.19) lies below the others' range.
The meaning of the error bars and of the open symbols is given in the caption, not in the figure.

(This script was plot_fig7.py before the residual figure became Figure 7.)

Usage:  python plot_fig8_al.py --summary <folder with al_summary.csv and al_vs_random.csv>
                               --out <revision_results/figures/Figure_AL_revised>
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
GAS_COLORS = {'He': '#3A76AF', 'H2': '#E07B28', 'N2': '#2E8B3A',
              'O2': '#C0312B', 'CH4': '#7B5EA7', 'CO2': '#8B5E3C'}
GAS_LABELS = {'He': 'He', 'H2': r'H$_2$', 'N2': r'N$_2$', 'O2': r'O$_2$',
              'CH4': r'CH$_4$', 'CO2': r'CO$_2$'}
BUDGETS = [0, 5, 10, 20, 40, 80]
# Strategy: line style, marker, legend label, x offset (in tick units) to keep CIs apart
STRATEGIES = {
    'random':     ('-',  's', 'Random Sampling', -0.12),
    'ensemble':   ('--', 'o', 'Deep Ensemble Active Learning', 0.0),
    'evidential': (':',  '^', 'Evidential Regression Active Learning', 0.12),
}
YLIM = (0.425, 1.0)
LW, MS, MEW, EDGE = 5.0, 22, 4.0, '#1a1a1a'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary', required=True)
    p.add_argument('--out', default=None, help='default: <summary>/Figure_AL_revised')
    a = p.parse_args()
    out = a.out or os.path.join(a.summary, 'Figure_AL_revised')
    s = pd.read_csv(os.path.join(a.summary, 'al_summary.csv'))
    d = pd.read_csv(os.path.join(a.summary, 'al_vs_random.csv'))

    fig, axes = plt.subplots(2, 3, figsize=(22, 14), constrained_layout=True)
    x = np.arange(len(BUDGETS), dtype=float)       # equal spacing 0, 5, 10, 20, 40, 80
    for ax, gas in zip(axes.flat, GASES):
        g = s[s.gas == gas]
        color = GAS_COLORS[gas]
        base = g[g.method == 'N = 0'].iloc[0]
        for strat, (ls, marker, _, dx) in STRATEGIES.items():
            r = g[g.method == strat].set_index('n_active').loc[BUDGETS[1:]]
            xs = np.r_[x[0], x[1:] + dx]
            ys = np.r_[base.r2_mean, r.r2_mean.to_numpy()]
            lo = np.r_[base.r2_ci_lo, r.r2_ci_lo.to_numpy()]
            hi = np.r_[base.r2_ci_hi, r.r2_ci_hi.to_numpy()]
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt='none', ecolor=color,
                        elinewidth=2.5, capsize=7, capthick=2.5, zorder=2)
            ax.plot(xs, ys, color=color, ls=ls, marker=marker, lw=LW, ms=MS,
                    markeredgecolor=EDGE, markeredgewidth=MEW, zorder=3)
            if strat == 'random':
                continue
            # Open symbol: paired difference from random sampling excludes zero
            dd = d[(d.gas == gas) & (d.method == strat)].set_index('n_active').loc[BUDGETS[1:]]
            sig = ((dd.dr2_ci_hi < 0) | (dd.dr2_ci_lo > 0)).to_numpy()
            ax.plot(xs[1:][sig], ys[1:][sig], ls='none', marker=marker, ms=MS,
                    markerfacecolor='white', markeredgecolor=EDGE, markeredgewidth=MEW,
                    zorder=4)

        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in BUDGETS])
        ax.set_xlim(x[0] - 0.3, x[-1] + 0.3)
        if gas == 'CO2':
            ax.set_ylim(np.floor((base.r2_ci_lo - 0.05) * 10) / 10, 1.0)
        else:
            ax.set_ylim(*YLIM)
        for sp in ax.spines.values():
            sp.set_linewidth(4.0)
            sp.set_color('#2d3436')
        ax.set_xlabel(r'$N_{\mathrm{active}}$', fontsize=36)
        ax.set_ylabel('$R^2$', fontsize=36)
        ax.tick_params(axis='both', labelsize=28, color='#2d3436', width=1.8,
                       direction='in', top=True, right=True, length=5)
        ax.text(0.75, 0.35, GAS_LABELS[gas], transform=ax.transAxes, fontsize=32,
                fontweight='bold')
        print(f'{gas}: N=0 {base.r2_mean:.3f} [{base.r2_ci_lo:.3f}, {base.r2_ci_hi:.3f}]')

    handles = [Line2D([0], [0], color='#444444', ls=ls, marker=marker, lw=2.5, ms=MS,
                      markeredgecolor=EDGE, label=label)
               for ls, marker, label, _ in STRATEGIES.values()]
    fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=28, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
