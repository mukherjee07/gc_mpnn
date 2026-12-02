#!/usr/bin/env python
# coding: utf-8
"""
Hydrocarbon test with different gas inputs (Comments 1.3, 2.3, 3.6): parity plots and the
level analysis, on the corrected hydrocarbon set (hc_reinfer.py).

The six-gas model (trained on He, H2, N2, O2, CH4 and CO2) was run with four gas inputs, five
runs each (seed 42 and seeds 1-4): d + Vd (Kinetic), d only, Vd only and d + Pc. Every run
predicts all 11 gases for each of the 63 hydrocarbon-test entries, so for the same polymers we
can see where the model places each hydrocarbon relative to its own predictions for the
training gases. The 11 polymer-silver salt complexes (C3H6 and C3H8 only) are drawn as open
symbols and left out of every metric and of the level analysis.

Outputs
  <figures>/Figure_9_hc_Kinetic.{pdf,png}    main text: Kinetic parity, seed-42 (original) run
  <figures>/Figure_10_hc_Vd_only.{pdf,png}   main text: Vd-only parity, seed-42 run
  <figures>/SI_hc_parity_inputs.{pdf,png}    SI: parity for the four gas inputs, seed-42 runs
  <summary>/hydrocarbon_levels.txt           predicted and measured level of each hydrocarbon
                                             relative to the model's CH4 and CO2 predictions

Usage:  python hc_descriptor_transfer.py --results <revision_results> --figures <dir> --summary <dir>
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

HC = ['C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10']
HC_TEX = {'C2H4': r'C$_2$H$_4$', 'C2H6': r'C$_2$H$_6$', 'C3H6': r'C$_3$H$_6$',
          'C3H8': r'C$_3$H$_8$', 'n-C4H10': r'$n$-C$_4$H$_{10}$'}
# Colours of the original hydrocarbon figure (Figures/7/Figure_8.ipynb)
HC_COLORS = {'C2H4': '#00b4d8', 'C2H6': '#e63946', 'C3H6': '#f4a261',
             'C3H8': '#2d6a4f', 'n-C4H10': '#c77dff'}
INPUTS = ['d + Vd', 'd only', 'Vd only', 'd + Pc']
INPUT_TEX = {'d + Vd': r'$d$ + $V_d$ (Kinetic)', 'd only': r'$d$ only',
             'Vd only': r'$V_d$ only', 'd + Pc': r'$d$ + $P_c$'}
SHORT_TEX = {'d + Vd': 'Kinetic', 'Vd only': r'$V_d$ only'}
TAGS = {'d + Vd': 'Kinetic', 'd only': 'Kinetic_d', 'Vd only': 'Kinetic_Vd', 'd + Pc': 'Kinetic_d_Pc'}
SEEDS = [42, 1, 2, 3, 4]


def sources(R):
    return {inp: {s: os.path.join(R, 'hc_corrected', f'allsix_{tag}_s{s}', 'inference_predictions_all.csv')
                  for s in SEEDS} for inp, tag in TAGS.items()}


def load(path):
    d = pd.read_csv(path)
    d['entry'] = np.arange(len(d)) // 11          # 11 gas rows per test entry, in file order
    d['complex'] = d.smiles_2.fillna('').str.contains('Ag')
    return d


def metrics(y, f):
    return {'r2': r2_score(y, f), 'r': pearsonr(y, f)[0], 'mae': np.mean(np.abs(f - y)),
            'bias': np.mean(f - y)}


def test_rows(d, hc):
    return d[(d.gas == hc) & d.y_true_log10.notna()]


def levels(src):
    """Per run and hydrocarbon (without the salt complexes): metrics, and the predicted and
    measured level relative to the model's own predictions for CH4 and CO2 on the same entries."""
    rows = []
    for inp in INPUTS:
        for seed in SEEDS:
            d = load(src[inp][seed])
            wide = d.pivot_table(index='entry', columns='gas', values='y_pred_log10', aggfunc='first')
            for hc in HC:
                t = test_rows(d, hc)
                t = t[~t.complex]
                w = wide.loc[t.entry]
                y, f = t.y_true_log10.to_numpy(), t.y_pred_log10.to_numpy()
                r = {'input': inp, 'seed': seed, 'hc': hc, 'n': len(t)}
                r.update(metrics(y, f))
                r['pred_minus_CH4'] = np.mean(f - w['CH4'].to_numpy())
                r['pred_minus_CO2'] = np.mean(f - w['CO2'].to_numpy())
                r['exp_minus_CH4'] = np.mean(y - w['CH4'].to_numpy())
                r['exp_minus_CO2'] = np.mean(y - w['CO2'].to_numpy())
                rows.append(r)
    return pd.DataFrame(rows)


# Plot style of the original hydrocarbon figure (Figures/7/Figure_8.ipynb, cell 0), as written there
GAS_LABEL = {'C2H4': r'$\mathbf{C_2H_4}$', 'C2H6': r'$\mathbf{C_2H_6}$', 'C3H6': r'$\mathbf{C_3H_6}$',
             'C3H8': r'$\mathbf{C_3H_8}$', 'n-C4H10': r'$n$-$\mathbf{C_4H_{10}}$'}
SPINE_COLOR = '#2d3436'
LABEL_SIZE = 21
TICK_SIZE = 21
ANNOT_SIZE = 22
SUB_SIZE = 18
MARKER_SIZE = 250
ALPHA = 1.00
SPINE_LW = 3.0
PANEL = (16 / 3, 11 / 2)          # panel size of the original 2 x 3 figure (16 x 11 in)
XLABEL = r'Experimental $p_i$ (log Barrer)'
YLABEL = r'Predicted $p_i$ (log Barrer)'


def style(ax):
    ax.tick_params(axis='both', labelsize=TICK_SIZE, direction='in', length=4, width=1.2)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5, integer=False))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, integer=False))
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_LW)
        spine.set_color(SPINE_COLOR)
    ax.set_facecolor('white')


def limits(frames):
    """Axis range of the original figure: symmetric padding around all plotted values."""
    v = np.concatenate([np.r_[d.y_true_log10, d.y_pred_log10] for d in frames])
    pad = 0.35 * (v.max() - v.min()) if v.max() != v.min() else 0.5
    lo, hi = v.min() - pad * 0.35, v.max() + pad * 0.35
    rng = hi - lo
    return lo - rng * 0.05, hi + rng * 0.05


def parity(ax, t, hc, lo, hi):
    n, c = t[~t.complex], t[t.complex]
    ax.scatter(n.y_true_log10, n.y_pred_log10, color=HC_COLORS[hc], alpha=ALPHA, s=MARKER_SIZE,
               edgecolors='k', linewidths=3.0, zorder=3)
    if len(c):   # polymer-silver salt complexes: open triangles, left out of the metrics
        ax.scatter(c.y_true_log10, c.y_pred_log10, marker='^', facecolors='white', s=MARKER_SIZE,
                   edgecolors=HC_COLORS[hc], linewidths=3.0, zorder=4)
    line, = ax.plot([lo, hi], [lo, hi], '--', color='black', lw=1.6, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    return line


def annotate(ax, lines):
    """Gas label and the text below it, at the positions of the original figure."""
    ax.text(0.05, 0.97, lines[0], transform=ax.transAxes, fontsize=ANNOT_SIZE + 1,
            fontweight='bold', va='top', ha='left')
    for y, s in zip([0.85, 0.76, 0.67], lines[1:]):
        ax.text(0.05, y, s, transform=ax.transAxes, fontsize=ANNOT_SIZE, color='k',
                va='top', ha='left')


FIVE_RUN_SIZE = SUB_SIZE   # relative to the R2 and r labels as in the revised Figure 5 (18 to 22)


def five_run(ax, lines, t):
    """Five-run values inside the panel, right-aligned in the lower-right corner (below the parity
    line), as in the revised Figure 5 (line spacing 1.3). The lines are drawn one by one from the
    bottom, so that each can be checked against the points. Returns the text objects and the number
    of points that a line covers (with a 2-pixel margin)."""
    fig = ax.figure
    fig.canvas.draw()
    step = FIVE_RUN_SIZE * 1.3 * fig.dpi / 72 / ax.get_window_extent().height
    objs = [ax.text(0.95, 0.05 + k * step, s, transform=ax.transAxes, fontsize=FIVE_RUN_SIZE,
                    ha='right', va='bottom', zorder=5) for k, s in enumerate(reversed(lines))]
    fig.canvas.draw()
    xy = ax.transData.transform(np.c_[t.y_true_log10, t.y_pred_log10])
    r = (MARKER_SIZE ** 0.5) / 2 * fig.dpi / 72 + 2      # marker radius in pixels, plus a margin
    n = 0
    for o in objs:
        b = o.get_window_extent()
        n += int(((xy[:, 0] + r > b.x0) & (xy[:, 0] - r < b.x1) &
                  (xy[:, 1] + r > b.y0) & (xy[:, 1] - r < b.y1)).sum())
    return objs, n


def place_five_run(groups, step=0.04, max_steps=25):
    """Draw the five-run text in every panel. `groups` lists the panels that share one axis range,
    each panel as (ax, parity line, text lines, plotted rows). Where the text would cover a point
    (the underpredicted points of some panels lie in the lower-right corner), the lower limit of both
    axes of that group is lowered in steps of `step` of the range, so the panel stays square and the
    points move up, clear of the text. Returns the number of steps taken for each group."""
    taken = []
    for panels in groups:
        lo, hi = panels[0][0].get_xlim()
        for k in range(max_steps + 1):
            drawn = [five_run(ax, lines, t) for ax, _, lines, t in panels]
            if sum(n for _, n in drawn) == 0 or k == max_steps:
                break
            for objs, _ in drawn:
                for o in objs:
                    o.remove()
            lo -= step * (hi - lo)
            for ax, line, _, _ in panels:
                ax.set_xlim(lo, hi)
                ax.set_ylim(lo, hi)
                line.set_data([lo, hi], [lo, hi])
        assert sum(n for _, n in drawn) == 0, 'the five-run text still covers a point'
        taken.append(k)
    return taken


def save(fig, out):
    fig.savefig(f'{out}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(f'{out}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Wrote {out}.pdf/.png')


def main_figure(src, summ, inp, out):
    d = load(src[inp][42])
    fig, axes = plt.subplots(2, 3, figsize=(3 * PANEL[0], 2 * PANEL[1]))
    fig.patch.set_facecolor('white')
    groups = []
    for idx, hc in enumerate(HC):
        ax = axes.flat[idx]
        t = test_rows(d, hc)
        n = t[~t.complex]
        m = metrics(n.y_true_log10.to_numpy(), n.y_pred_log10.to_numpy())
        line = parity(ax, t, hc, *limits([t]))
        s = summ.loc[(inp, hc)]
        groups.append([(ax, line, ['Mean of 5 runs:', f'$R^2 = {s.r2_mean:.2f} \\pm {s.r2_sd:.2f}$',
                                   f'MAE = {s.mae_mean:.2f}'], t)])
        annotate(ax, [GAS_LABEL[hc], f"$R^2 = {m['r2']:.3f}$", f"$r = {m['r']:.3f}$",
                      f'({SHORT_TEX[inp]})'])
        ax.set_xlabel(XLABEL, fontsize=LABEL_SIZE, labelpad=6)
        ax.set_ylabel(YLABEL, fontsize=LABEL_SIZE, labelpad=6)
        style(ax)
        print(f"{inp}, seed 42, {hc}: R2 {m['r2']:.3f} r {m['r']:.3f}; five runs "
              f"{s.r2_mean:.3f} +/- {s.r2_sd:.3f}")
    leg = axes.flat[5]
    leg.axis('off')
    ms = MARKER_SIZE ** 0.5
    leg.legend(handles=[Line2D([], [], ls='', marker='o', ms=ms, mfc='0.6', mec='k', mew=3.0,
                               label='Homopolymers and\ncopolymers'),
                        Line2D([], [], ls='', marker='^', ms=ms, mfc='white', mec='0.3', mew=3.0,
                               label='Polymer–silver salt\ncomplexes (not included\nin the metrics)')],
               loc='center', fontsize=SUB_SIZE, frameon=False, labelspacing=1.2)
    fig.tight_layout(pad=2.0, h_pad=3.0, w_pad=2.5)
    # after the layout, so that the overlap check sees the final axes
    for hc, k in zip(HC, place_five_run(groups)):
        print(f'  {inp}, {hc}: lower axis limit lowered by {k} x 4% of the range for the five-run text')
    save(fig, out)


def si_figure(src, summ, out):
    data = {inp: load(src[inp][42]) for inp in INPUTS}
    fig, axes = plt.subplots(len(INPUTS), len(HC), figsize=(len(HC) * PANEL[0], len(INPUTS) * PANEL[1]))
    fig.patch.set_facecolor('white')
    groups = []
    for j, hc in enumerate(HC):
        ts = {inp: test_rows(data[inp], hc) for inp in INPUTS}
        lo, hi = limits(list(ts.values()))       # same range in each column
        groups.append([])
        for i, inp in enumerate(INPUTS):
            ax = axes[i, j]
            line = parity(ax, ts[inp], hc, lo, hi)
            s = summ.loc[(inp, hc)]
            groups[-1].append((ax, line, ['Mean of 5 runs:', f'$R^2 = {s.r2_mean:.2f} \\pm {s.r2_sd:.2f}$',
                                          f'bias = {s.bias_mean:+.2f}'], ts[inp]))
            annotate(ax, [GAS_LABEL[hc], INPUT_TEX[inp]])
            # labels as in the original 1 x 5 version (Figure_8.ipynb, cell 1): x on every panel,
            # y on the first column only
            ax.set_xlabel(XLABEL, fontsize=LABEL_SIZE, labelpad=6)
            if j == 0:
                ax.set_ylabel(YLABEL, fontsize=LABEL_SIZE, labelpad=6)
            style(ax)
    fig.tight_layout(pad=2.0, h_pad=3.0, w_pad=2.5)
    for hc, k in zip(HC, place_five_run(groups)):
        print(f'  SI column {hc}: lower axis limit lowered by {k} x 4% of the range for the five-run text')
    save(fig, out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--figures', required=True)
    p.add_argument('--summary', required=True)
    a = p.parse_args()
    src = sources(a.results)
    for inp in INPUTS:
        for seed in SEEDS:
            assert os.path.exists(src[inp][seed]), src[inp][seed]

    lv = levels(src)
    # Five-run means per input and hydrocarbon (each run over the same test samples)
    g = lv.groupby(['input', 'hc'])
    summ = g[['r2', 'r', 'mae', 'bias', 'pred_minus_CH4', 'pred_minus_CO2',
              'exp_minus_CH4', 'exp_minus_CO2']].mean().add_suffix('_mean')
    summ = summ.join(g[['r2', 'mae', 'bias']].std(ddof=1).add_suffix('_sd'))
    summ['n'] = g['n'].first()

    os.makedirs(a.figures, exist_ok=True)
    os.makedirs(a.summary, exist_ok=True)
    main_figure(src, summ, 'd + Vd', os.path.join(a.figures, 'Figure_9_hc_Kinetic'))
    main_figure(src, summ, 'Vd only', os.path.join(a.figures, 'Figure_10_hc_Vd_only'))
    si_figure(src, summ, os.path.join(a.figures, 'SI_hc_parity_inputs'))

    n_all = int(lv[(lv.input == 'd + Vd') & (lv.seed == 42)].n.sum())
    lines = ['Hydrocarbon test (corrected SMILES, without the 11 polymer-silver salt complexes),',
             'six-gas model, four gas inputs (mean of 5 runs: seed 42 and 1-4).',
             'pred-CH4 / pred-CO2: predicted log10 P of the hydrocarbon minus the same model\'s',
             'prediction for CH4 / CO2 on the same entries; exp-CH4 / exp-CO2: the measured value',
             'minus those predictions. All in log10 Barrer, averaged over the measured samples.', '']
    cols = ['n', 'r2_mean', 'r2_sd', 'r_mean', 'mae_mean', 'bias_mean', 'pred_minus_CH4_mean',
            'pred_minus_CO2_mean', 'exp_minus_CH4_mean', 'exp_minus_CO2_mean']
    lines.append(summ[cols].round(3).to_string())
    lines.append('')
    w = lv.assign(**{c: lv[c] * lv.n for c in ['mae', 'bias', 'pred_minus_CH4', 'pred_minus_CO2',
                                                  'exp_minus_CH4', 'exp_minus_CO2']})
    tot = w.groupby(['input', 'seed']).sum(numeric_only=True)
    for c in ['mae', 'bias', 'pred_minus_CH4', 'pred_minus_CO2', 'exp_minus_CH4', 'exp_minus_CO2']:
        tot[c] = tot[c] / tot['n']
    allhc = tot.groupby('input')[['mae', 'bias', 'pred_minus_CH4', 'pred_minus_CO2',
                                  'exp_minus_CH4', 'exp_minus_CO2']].mean()
    lines.append(f'All {n_all} samples (sample-weighted, mean of 5 runs):')
    lines.append(allhc.round(3).to_string())
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(a.summary, 'hydrocarbon_levels.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
