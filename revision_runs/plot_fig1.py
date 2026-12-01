#!/usr/bin/env python
# coding: utf-8
"""
Revised Figure 1 (Comment 3.1): distribution of polymer classes over the 715 polymers used in
this work (the original figure counted all 1,050 rows of the source file).

The classes come from the same SMARTS rules as the residual analysis of Figure 7
(Figures/6_error_analysis/residual_analysis.ipynb, block 1), which this script runs as written,
so that the two figures classify the polymers identically.

Usage:  python plot_fig1.py --notebook <residual_analysis.ipynb> --mapping <SI_dataset_mapping.csv>
                            --out <revision_results/figures/Figure_1_revised>
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def classifier(notebook):
    src = ''.join(json.load(open(notebook))['cells'][0]['source'])
    src = src[:src.index('# ── Load & classify')]      # rules and helpers only
    ns = {}
    exec(src, ns)
    return lambda smi: ns['classify_polymer'](ns['smiles_to_mol'](smi))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--notebook', required=True)
    p.add_argument('--mapping', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    classify = classifier(a.notebook)
    m = pd.read_csv(a.mapping)
    used = m[m.used].drop_duplicates('source_row')
    assert len(used) == 715, len(used)
    used = used.assign(cls=used.smiles.map(classify))
    counts = used.cls.value_counts()
    n = len(used)

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix'})
    order = counts.sort_values()
    colors = ['#d9534f' if c == 'Unclassified' else ('#2e7d6b' if v >= 50 else '#4a7ab8')
              for c, v in order.items()]
    fig, ax = plt.subplots(figsize=(4.4, 7.6))
    ax.barh(range(len(order)), order.to_numpy(), color=colors, edgecolor='black', linewidth=0.5)
    for i, v in enumerate(order.to_numpy()):
        ax.text(v + counts.max() * 0.01, i, str(v), va='center', fontsize=9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order.index, fontsize=10)
    ax.set_xlabel(f'Number of polymers (total {n})', fontsize=11)
    ax.set_xlim(0, counts.max() * 1.15)
    ax.grid(axis='x', color='0.85', lw=0.6)
    ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{a.out}.{ext}', dpi=300, bbox_inches='tight')

    top3 = counts.iloc[:3]
    print(f'{n} polymers in {len(counts)} classes (including Unclassified)')
    for c, v in counts.items():
        print(f'  {c:35s} {v:4d}  {100 * v / n:5.1f}%')
    print(f'Top three: {", ".join(top3.index)} = {top3.sum()} ({100 * top3.sum() / n:.1f}%)')
    rest = counts.drop(list(top3.index) + ['Unclassified'], errors='ignore')
    print(f'Other named classes: {len(rest)}, of which {int((rest < 10).sum())} have fewer than 10 polymers')
    print(f'Wrote {a.out}.pdf/.png')


if __name__ == '__main__':
    main()
