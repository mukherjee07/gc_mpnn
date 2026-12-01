#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 4 (Comments 3.2, 3.3 and 3.10): held-out test R2 of every descriptor
set for all six gases, with the corrected N2 critical pressure.

Same layout as the original figure (Figures/2/Figure2.ipynb). Changes:
  - every set is shown for all six gases, and each mean is over the same six gases;
  - Thermodynamic, Thermo + Kinetic and Full use the corrected N2 Pc (33.98 bar);
  - d only and d + Pc (its own searches) are added next to the six sets;
  - the Kinetic, d-only and d + Pc bars are the mean of five runs, with the seed
    standard deviation;
  - the colours are a colour-blind-safe palette (in the original tab10 colours, the
    Kinetic and Thermo + Kinetic bars look the same to protan readers).
The error bars on the Mean group are the standard deviation across the six gases.

Usage:  python plot_fig4.py --results <revision_results folder>
"""

import argparse
import os
import re

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
GAS_TEX = {'He': 'He', 'H2': r'H$_2$', 'N2': r'N$_2$', 'O2': r'O$_2$',
           'CH4': r'CH$_4$', 'CO2': r'CO$_2$'}
# Row in descriptor_sets_final.txt (single runs) or gas_input in d_pc_logo.csv (five runs)
# -> legend label, colour
SETS = {
    'Thermodynamic':      ('Thermodynamic', '#2a78d6'),
    'd + Vd':             ('Kinetic (mean of 5 runs)', '#eb6834'),
    'Thermo_and_Kinetic': ('Thermo + Kinetic', '#1baf7a'),
    'Electrostatics':     ('Electrostatics', '#eda100'),
    'Full':               ('All above', '#e87ba4'),
    'OneHot':             ('One Hot Encoder', '#008300'),
    'd only':             (r'$d$ only (mean of 5 runs)', '#6250d6'),
    'd + Pc':             (r'$d$ + $P_c$ (mean of 5 runs)', '#e34948'),
}
FIVE_RUN = ['d + Vd', 'd only', 'd + Pc']


def read_table(path):
    rows = {}
    for line in open(path):
        m = re.match(r'^(\S.*?)\s{2,}(\S.*)$', line.rstrip())
        if not m or m.group(1).strip() == '':
            continue
        vals = m.group(2).split()
        if len(vals) == 7 and m.group(1) in SETS:
            rows[m.group(1)] = [float(v) for v in vals[:6]]
    return pd.DataFrame(rows, index=GASES)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--out', default=None, help='default: <results>/figures/Figure_4_revised')
    a = p.parse_args()
    out = a.out or os.path.join(a.results, 'figures', 'Figure_4_revised')

    r2 = read_table(os.path.join(a.results, 'summary_batch2', 'descriptor_sets_final.txt'))
    five = pd.read_csv(os.path.join(a.results, 'summary_d_pc', 'd_pc_logo.csv'))
    sd = {}
    for key in FIVE_RUN:
        f = five[five.gas_input == key].set_index('test_gas').loc[GASES]
        r2[key] = f.r2_mean.to_numpy()
        sd[key] = f.r2_sd.to_numpy()
    r2 = r2[list(SETS)]
    print(r2.round(3))
    print('means:', r2.mean().round(3).to_dict())

    mpl.rcParams.update({
        'text.usetex': True, 'font.family': 'serif',
        'axes.labelsize': 36, 'xtick.labelsize': 30, 'ytick.labelsize': 30,
        'legend.fontsize': 24, 'legend.title_fontsize': 26,
        'axes.linewidth': 2, 'xtick.major.width': 2.0, 'ytick.major.width': 2.0,
        'xtick.direction': 'in', 'ytick.direction': 'in',
    })
    fig, ax = plt.subplots(figsize=(18, 7))
    x = np.arange(len(GASES) + 1)
    n = len(SETS)
    w = 0.1
    err_kw = {'elinewidth': 1.8, 'ecolor': 'black', 'capsize': 4, 'capthick': 1.8}
    for i, (key, (label, color)) in enumerate(SETS.items()):
        vals = np.r_[r2[key].mean(), r2[key].to_numpy()]
        errs = np.zeros(len(x))
        errs[0] = r2[key].std(ddof=1)        # spread across the six gases
        if key in sd:
            errs[1:] = sd[key]               # run-to-run spread for each gas
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, vals, width=w, color=color, label=label, edgecolor='black',
                      linewidth=2.0, yerr=errs, error_kw=err_kw)

    ax.axhline(1.0, linestyle='--', linewidth=2.5, color='black')
    ax.axhline(0.0, linewidth=1.5, color='black')
    ax.set_xticks(x)
    ax.set_xticklabels(['Mean'] + [GAS_TEX[g] for g in GASES])
    ax.set_ylabel(r'Held-out test $R^2$')
    ax.set_xlabel('Held-out gas', labelpad=18)
    ax.set_ylim(-0.45, 1.2)
    ax.set_axisbelow(True)
    ax.grid(axis='y', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.legend(title='Descriptor Set', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
