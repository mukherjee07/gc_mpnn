#!/usr/bin/env python
# coding: utf-8
"""
New SI figure (Comment 1.3): observed bias of each LOGO model on its held-out gas
against the offset predicted by the nearest-gas rule.

The nearest-gas offset is the difference in mean log10 permeability between the
held-out gas and its nearest training gas in the standardized descriptor space, over
the 291 polymers measured for all six gases. The observed bias is the model's mean
signed error on the held-out gas.
  (a) the five descriptor sets, d alone and Vd alone (42 models; five-run mean bias,
      except Vd alone, which is one run)
  (b) every single descriptor except |q| (48 models)
The d-only points are highlighted: for O2 and CO2 the model interpolates along d
instead of copying the level of the nearest gas.

Usage:  python plot_nearest_gas.py --results <revision_results folder>
"""

import argparse
import os
import re

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ENTRY = re.compile(r'(\w+)->(\w+)\s+([+-]\d+\.\d+)/([+-]\d+\.\d+)')
GAS_TEX = {'He': 'He', 'H2': r'H$_2$', 'N2': r'N$_2$', 'O2': r'O$_2$',
           'CH4': r'CH$_4$', 'CO2': r'CO$_2$'}
OTHER, D_ONLY = '#2a78d6', '#eb6834'


def read(path):
    rows = []
    for line in open(path):
        name = line.split()[0] if line.strip() else ''
        for test, near, off, bias in ENTRY.findall(line):
            rows.append(dict(model=name, gas=test, nearest=near,
                             offset=float(off), bias=float(bias)))
    return pd.DataFrame(rows)


def panel(ax, df, title):
    d = df.model == 'Kinetic_d'
    r = np.corrcoef(df.offset, df.bias)[0, 1]
    lim = (-1.6, 1.6)
    ax.plot(lim, lim, ls='--', lw=2, color='black', zorder=1)
    ax.axhline(0, color='#c3c2b7', lw=1, zorder=0)
    ax.axvline(0, color='#c3c2b7', lw=1, zorder=0)
    ax.scatter(df.offset[~d], df.bias[~d], s=130, color=OTHER, edgecolors='white',
               linewidths=1.2, zorder=2, label='Other models')
    ax.scatter(df.offset[d], df.bias[d], s=170, marker='D', color=D_ONLY,
               edgecolors='white', linewidths=1.2, zorder=3, label=r'$d$ alone')
    # Labels sit in the empty space away from the parity line: O2 below right, CO2 above left
    spots = {'O2': ((0.80, -0.50), 'left'), 'CO2': ((-0.78, 0.42), 'right')}
    for _, row in df[d & df.gas.isin(['O2', 'CO2'])].iterrows():
        xy, ha = spots[row.gas]
        ax.annotate(f'$d$ alone,\n{GAS_TEX[row.gas]} held out', (row.offset, row.bias),
                    xytext=xy, ha=ha, va='center', fontsize=20, linespacing=1.2,
                    arrowprops=dict(arrowstyle='-', color='#52514e', lw=1.2, shrinkB=6))
    ax.text(0.04, 0.95, f'$r = {r:.2f}$ ({len(df)} models)', transform=ax.transAxes,
            ha='left', va='top', fontsize=24)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=24, pad=12)
    ax.set_xlabel(r'Nearest-gas offset (log$_{10}$ Barrer)')
    ax.tick_params(direction='in', top=True, right=True, length=6, width=2)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--out', default=None, help='default: <results>/figures/Figure_S_nearest_gas')
    a = p.parse_args()
    out = a.out or os.path.join(a.results, 'figures', 'Figure_S_nearest_gas')
    sets = read(os.path.join(a.results, 'summary_seeds_sets', 'nearest_gas_bias_5run.txt'))
    single = read(os.path.join(a.results, 'summary_batch2', 'nearest_gas_single_descriptors.txt'))
    assert len(sets) == 42 and len(single) == 48, (len(sets), len(single))

    mpl.rcParams.update({'text.usetex': True, 'font.family': 'serif',
                         'axes.labelsize': 26, 'xtick.labelsize': 22, 'ytick.labelsize': 22,
                         'legend.fontsize': 22, 'axes.linewidth': 2})
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.4))
    ra = panel(axes[0], sets, r'(a) Descriptor sets, $d$ alone and $V_d$ alone')
    rb = panel(axes[1], single, r'(b) Single descriptors')
    axes[0].set_ylabel(r'Observed bias (log$_{10}$ Barrer)')
    axes[0].legend(loc='lower right', frameon=False, handletextpad=0.3)
    print(f'r(a) = {ra:.3f} over {len(sets)};  r(b) = {rb:.3f} over {len(single)}')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
