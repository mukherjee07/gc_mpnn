#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 1 (Comment 3.1): distribution of polymer classes over the 715 polymers used in
this work (the original figure counted all 1,050 rows of the source file).

Both the classification and the plot are the author's original code, run as written from
polymer_dataset/surrogate/Ramprasad/polymer_dataset_analysis/polymer_classification.ipynb:
  - cell 0: SMILES preprocessing and the SMARTS classification rules (up to the HELPER section);
  - cell 1: the bar chart that produced the original Figure 1 (polymer_class_distribution.pdf).
The only change is that the hard-coded `labels` and `counts` of cell 1 are replaced by the counts
over the 715 polymers, with the same label shortenings as in the original figure.

Usage:  python plot_fig1.py --notebook <polymer_classification.ipynb> --mapping <SI_dataset_mapping.csv>
                            --out <revision_results/figures/Figure_1_revised>
"""
import argparse
import json
import re

import matplotlib
matplotlib.use('Agg')
import pandas as pd

# label shortenings used in the original figure (cell 1 of the notebook)
SHORT = {'Polyarylate (aromatic polyester)': 'Polyarylate (arom. polyester)',
         'Polysulfone (generic)': 'Polysulfone'}


def cell(notebook, i):
    return ''.join(json.load(open(notebook))['cells'][i]['source'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--notebook', required=True)
    p.add_argument('--mapping', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()

    rules = cell(a.notebook, 0)
    rules = rules[:rules.index('# ═══════════════════════════════════════════════════════════════\n# HELPER')]
    ns = {}
    exec(rules, ns)

    m = pd.read_csv(a.mapping)
    used = m[m.used].drop_duplicates('source_row')
    assert len(used) == 715, len(used)
    counts = used.smiles.map(lambda s: ns['classify_polymer'](ns['smiles_to_mol'](s))[0]).value_counts()
    labels = [SHORT.get(c, c) for c in counts.index]

    plot = cell(a.notebook, 1)
    plot = plot.replace('%matplotlib inline\n', '').replace('plt.show()', '')
    plot, n1 = re.subn(r'labels = \[.*?\]\ncounts = \[[^\]]*\]',
                       f'labels = {labels!r}\ncounts = {counts.tolist()!r}', plot, flags=re.S)
    plot, n2 = re.subn(r'pdf_path = os\.path\.join\(script_dir, "polymer_class_distribution\.pdf"\)',
                       f'pdf_path = {a.out + ".pdf"!r}', plot)
    assert n1 == 1 and n2 == 1, (n1, n2)
    # With the smaller maximum (218 instead of 273), the x-limit falls just below the 400 tick, whose
    # (invisible) label still makes tight_layout shrink the axis and clip the x-label. Dropping the ticks
    # beyond the limit keeps the original axis width; the visible ticks are unchanged.
    plot = plot.replace('plt.tight_layout(pad=1.0)',
                        'plt.tight_layout(pad=1.0)\nfig.canvas.draw()\n'
                        'ax.set_xticks([t for t in ax.get_xticks() if t <= ax.get_xlim()[1]])\n'
                        'plt.tight_layout(pad=1.0)', 1)
    plot += f'\nfig.savefig({a.out + ".png"!r}, bbox_inches="tight", dpi=300)\n'
    exec(plot, {})

    n = int(counts.sum())
    top3 = counts.iloc[:3]
    print(f'{n} polymers in {len(counts)} classes (including Unclassified)')
    for c, v in counts.items():
        print(f'  {c:35s} {v:4d}  {100 * v / n:5.1f}%')
    print(f'Top three: {", ".join(top3.index)} = {top3.sum()} ({100 * top3.sum() / n:.1f}%)')
    print(f'Wrote {a.out}.pdf/.png')


if __name__ == '__main__':
    main()
