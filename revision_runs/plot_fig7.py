#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 7 (residuals by polymer class; Figure 6 of the original manuscript).

The original notebook (Figures/6_error_analysis/residual_analysis.ipynb) assigned each test
residual to a polymer class by matching its experimental value to the source file within 1e-4,
which can pick up a different polymer with the same value (and the rows that RDKit cannot parse).
Here each residual of the original Kinetic run is assigned by its polymer: the SMILES come from a
revision run of the same LOGO split (seed 1, identical test order, checked on y_true), and the
class from the notebook's own SMARTS rules (block 1), as in Figure 1. The plotting code is the
notebook's block 3, run as written.

Usage:  python plot_fig7.py --notebook <residual_analysis.ipynb> --orig <Figures/6_error_analysis>
                            --results <revision_results> --out <revision_results/figures/Figure_7_revised.pdf>
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

GASES = ['CO2', 'CH4', 'H2', 'O2', 'N2', 'He']


def cell(notebook, i):
    return ''.join(json.load(open(notebook))['cells'][i]['source'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--notebook', required=True)
    p.add_argument('--orig', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    ns = {}
    src0 = cell(a.notebook, 0)
    exec(src0[:src0.index('# ── Load & classify')], ns)
    classify = lambda smi: ns['classify_polymer'](ns['smiles_to_mol'](smi))

    residuals_by_class = {g: defaultdict(list) for g in GASES}
    for g in GASES:
        orig = pd.read_csv(os.path.join(a.orig, f'Kinetic_test_{g}_predictions.csv'))
        tagged = pd.read_csv(glob.glob(os.path.join(a.results, '*', f'seeds_Kinetic_{g}_s1',
                                                    'test_predictions_with_smiles.csv'))[0])
        assert len(orig) == len(tagged) and np.allclose(orig.y_true, tagged.y_true), g
        cls = tagged.smiles.map(classify)
        for c, r in zip(cls, orig.residual):
            residuals_by_class[g][c].append(float(r))
        print(f'{g}: {len(orig)} residuals, {cls.nunique()} classes')

    # Show the same classes in every panel (at least 5 test samples for every gas), so that the
    # class names under the bottom row apply to all six panels; the names carry no n, since
    # the shaded bars show the number of test samples of each class in each panel
    common = [c for c in residuals_by_class[GASES[0]]
              if c not in ('Unmatched', 'Parse Error') and all(len(residuals_by_class[g][c]) >= 5 for g in GASES)]
    residuals_by_class = {g: {c: residuals_by_class[g][c] for c in common} for g in GASES}
    src3 = cell(a.notebook, 3)
    for old, new in [('OUT_PDF = "residuals_by_polymer_class.pdf"', f'OUT_PDF = {a.out!r}'),
                     ('n_labels = [f"{c}\\n(n={len(filtered[c])})" for c in sorted_classes]',
                      'n_labels = list(sorted_classes)')]:
        assert src3.count(old) == 1, old
        src3 = src3.replace(old, new)
    ns3 = {'residuals_by_class': residuals_by_class, 'MIN_N': 5}
    exec(src3, ns3)
    print(f'{len(common)} classes in every panel:', common)
    for g in GASES:
        print(g, {c: len(residuals_by_class[g][c]) for c in common})


if __name__ == '__main__':
    main()
