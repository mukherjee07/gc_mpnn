#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 5 (Comment 2.3): parity plots of the original Kinetic LOGO run for the
six held-out gases, now with the mean +/- standard deviation of R2 over five runs
(the original run and seeds 1-4) in each panel.

Same layout and colours as the original figure (Figures/4/Figure_5.ipynb).

Usage:  python plot_fig5.py --runs <Figures/4/logo_with_optuna_round_five>
                            --seeds <revision_results/summary/seeds_summary.csv>
                            --out <revision_results/figures/Figure_5_revised>
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
GAS_COLORS = {'He': 'tab:blue', 'H2': 'tab:orange', 'N2': 'tab:green',
              'O2': 'tab:red', 'CH4': 'tab:purple', 'CO2': 'tab:brown'}
GAS_TEX = {'He': r'He', 'H2': r'H$_2$', 'N2': r'N$_2$', 'O2': r'O$_2$',
           'CH4': r'CH$_4$', 'CO2': r'CO$_2$'}
SHIFT = 10.0          # targets are stored as log10(P) - 10
FS = 20


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', required=True)
    p.add_argument('--seeds', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--pred-template', default='{runs}/{gas}/v2.0/Kinetic_test_{gas}_predictions.csv',
                   help='prediction file of the run to plot, with {runs} and {gas}')
    p.add_argument('--gas-input', default=None,
                   help="row filter for a seeds table with a gas_input column (e.g. 'd only')")
    p.add_argument('--tag', default=None, help='descriptor label under r in each panel')
    a = p.parse_args()
    seeds = pd.read_csv(a.seeds)
    if a.gas_input is not None:
        seeds = seeds[seeds.gas_input == a.gas_input]
    seeds = seeds.rename(columns={'test_gas': 'gas'}).set_index('gas')

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for idx, (ax, gas) in enumerate(zip(axes.flat, GASES)):
        df = pd.read_csv(a.pred_template.format(runs=a.runs, gas=gas))
        df.columns = df.columns.str.strip()
        y, f = df['y_true'].to_numpy() + SHIFT, df['y_pred'].to_numpy() + SHIFT
        ok = np.isfinite(y) & np.isfinite(f)
        y, f = y[ok], f[ok]
        r2, r = r2_score(y, f), pearsonr(y, f)[0]
        m, s = seeds.loc[gas, 'r2_mean'], seeds.loc[gas, 'r2_sd']
        print(f'{gas}: original run R2 {r2:.3f} r {r:.3f}; five runs {m:.3f} +/- {s:.3f}')

        lo, hi = min(y.min(), f.min()), max(y.max(), f.max())
        pad = (hi - lo) * 0.05
        lo, hi = lo - pad, hi + pad
        ax.scatter(y, f, s=100, alpha=0.85, color=GAS_COLORS[gas], edgecolors='black',
                   linewidths=2.5, zorder=2)
        ax.plot([lo, hi], [lo, hi], ls='--', color='black', lw=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        if idx % 3 == 0:
            ax.set_ylabel(r'Predicted $p_i$ (log Barrer)', fontsize=FS + 2)
        if idx >= 3:
            ax.set_xlabel(r'Experimental $p_i$ (log Barrer)', fontsize=FS + 2)
        ax.tick_params(axis='both', labelsize=FS, direction='in', length=6, width=2.5,
                       top=True, right=True)
        for sp in ax.spines.values():
            sp.set_linewidth(3.0)
            sp.set_color('#2d3436')
        ax.text(0.05, 0.88, GAS_TEX[gas], transform=ax.transAxes, fontsize=FS + 2,
                fontweight='bold')
        ax.text(0.05, 0.78, f'$R^2 = {r2:.3f}$', transform=ax.transAxes, fontsize=FS + 2)
        ax.text(0.05, 0.68, f'$r = {r:.3f}$', transform=ax.transAxes, fontsize=FS + 2)
        if a.tag:
            ax.text(0.05, 0.58, f'({a.tag})', transform=ax.transAxes, fontsize=FS)
        # Lower-right corner, below the parity line, is empty in every panel
        ax.text(0.95, 0.06, f'Mean of 5 runs:\n$R^2 = {m:.3f} \\pm {s:.3f}$',
                transform=ax.transAxes, fontsize=FS - 2, ha='right', va='bottom',
                linespacing=1.3)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Wrote {a.out}.pdf and {a.out}.png')


if __name__ == '__main__':
    main()
