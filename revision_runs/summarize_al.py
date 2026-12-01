#!/usr/bin/env python
# coding: utf-8
"""
Summarize the active-learning runs (Comments 3.8 and 3.9).

Reads the al_<gas>_<strategy>_N<n>_s<seed> task folders in --results. Extract the
active-learning archives and the batch 1 archive (its seeds_Kinetic_* runs give the
N = 0 point) into one folder. Writes into --outdir:

  al_runs.csv       one row per run and method: R2, MAE and bias on the fixed test subset
  al_summary.csv    mean, SD and 95% CI (t, over the paired seeds) per gas, method and N
  al_vs_random.csv  paired difference from random sampling (same seed, same N), with 95% CI

Methods
  random, ensemble, evidential  model retrained with the N acquired samples
  <strategy> + offset           no retraining: the N = 0 model shifted by the mean residual
                                of the same N acquired samples (Comment 3.9)
  <strategy> + offset/slope     the same with a linear fit of y_true on y_pred
  N = 0                         the Kinetic LOGO run with the same seed, on the same test subset

Usage:  python summarize_al.py --results /path/to/extracted/results
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_batch1 import GASES, REF, task_csv  # noqa: E402

TASK = re.compile(r'al_(\w+?)_(random|ensemble|evidential)_N(\d+)_s(\d+)$')
METRICS = ['r2', 'mae', 'bias']


def metrics(y_true, y_pred):
    res = y_pred - y_true
    return {'r2': 1 - np.sum(res ** 2) / np.sum((y_true - y_true.mean()) ** 2),
            'mae': np.mean(np.abs(res)), 'bias': np.mean(res)}


def base_predictions(results, gas, seed):
    """N = 0 predictions for every held-out-gas sample, in LOGO test order."""
    f = (os.path.join(REF, f'original_Kinetic_test_{gas}_predictions.csv') if seed == 42
         else task_csv(results, f'seeds_Kinetic_{gas}_s{seed}'))
    return None if f is None else pd.read_csv(f)['y_pred'].to_numpy()


def collect(results):
    rows, test_sets = [], {}
    for d in sorted(glob.glob(os.path.join(results, 'al_*'))):
        m = TASK.match(os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, 'DONE')):
            continue
        gas, strategy, n, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        split = pd.read_csv(os.path.join(d, 'al_split.csv'))
        pred = pd.read_csv(os.path.join(d, 'test_predictions_with_smiles.csv'))
        y = split['y_true'].to_numpy()
        test = split.loc[split.role == 'test', 'index'].to_numpy()
        acq = split.loc[split.role == 'acquired', 'index'].to_numpy()
        # Every strategy and budget with the same seed must share the test subset
        if (gas, seed) in test_sets:
            assert np.array_equal(test_sets[(gas, seed)], test), f'{d}: different test subset'
        test_sets[(gas, seed)] = test
        assert np.array_equal(pred['index'].to_numpy(), test)
        key = {'gas': gas, 'n_active': n, 'seed': seed}
        rows.append({**key, 'method': strategy,
                     **metrics(pred.y_true.to_numpy(), pred.y_pred.to_numpy())})
        base = base_predictions(results, gas, seed)
        if base is not None:
            assert len(base) == len(y), f'{gas} seed {seed}: N = 0 predictions do not match'
            offset = np.mean(y[acq] - base[acq])
            rows.append({**key, 'method': f'{strategy} + offset',
                         **metrics(y[test], base[test] + offset)})
            slope, intercept = np.polyfit(base[acq], y[acq], 1)
            rows.append({**key, 'method': f'{strategy} + offset/slope',
                         **metrics(y[test], slope * base[test] + intercept)})
    for (gas, seed), test in test_sets.items():
        base = base_predictions(results, gas, seed)
        if base is not None:
            y = pd.read_csv(glob.glob(os.path.join(results, f'al_{gas}_*_s{seed}', 'al_split.csv'))[0])
            rows.append({'gas': gas, 'n_active': 0, 'seed': seed, 'method': 'N = 0',
                         **metrics(y['y_true'].to_numpy()[test], base[test])})
    return pd.DataFrame(rows)


def mean_ci(v):
    v = np.asarray(v, float)
    m, n = v.mean(), len(v)
    if n < 2:
        return m, np.nan, np.nan, np.nan
    sd = v.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return m, sd, m - h, m + h


def summarize(runs):
    out = []
    for (gas, method, n), g in runs.groupby(['gas', 'method', 'n_active']):
        row = {'gas': gas, 'method': method, 'n_active': n, 'n_seeds': len(g)}
        for k in METRICS:
            row[f'{k}_mean'], row[f'{k}_sd'], row[f'{k}_ci_lo'], row[f'{k}_ci_hi'] = mean_ci(g[k])
        out.append(row)
    return pd.DataFrame(out)


def paired_vs_random(runs):
    out = []
    ref = runs[runs.method == 'random'].set_index(['gas', 'n_active', 'seed'])
    for method in sorted(set(runs.method) - {'random', 'N = 0'}):
        sub = runs[runs.method == method].set_index(['gas', 'n_active', 'seed'])
        both = sub.join(ref, rsuffix='_random', how='inner')
        for (gas, n), g in both.groupby(level=['gas', 'n_active']):
            row = {'gas': gas, 'method': method, 'n_active': n, 'n_pairs': len(g)}
            for k in ['r2', 'mae']:
                row[f'd{k}_mean'], _, row[f'd{k}_ci_lo'], row[f'd{k}_ci_hi'] = \
                    mean_ci(g[k] - g[f'{k}_random'])
            out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='folder with the task subfolders')
    p.add_argument('--outdir', default=None, help='default: <results>/summary_al')
    a = p.parse_args()
    outdir = a.outdir or os.path.join(a.results, 'summary_al')
    os.makedirs(outdir, exist_ok=True)
    pd.set_option('display.width', 200)

    runs = collect(a.results)
    if runs.empty:
        sys.exit('no finished al_* tasks found')
    summary, diffs = summarize(runs), paired_vs_random(runs)
    runs.to_csv(os.path.join(outdir, 'al_runs.csv'), index=False)
    summary.to_csv(os.path.join(outdir, 'al_summary.csv'), index=False)
    diffs.to_csv(os.path.join(outdir, 'al_vs_random.csv'), index=False)

    show = ['N = 0', 'random', 'ensemble', 'evidential', 'random + offset', 'random + offset/slope']
    for gas in [g for g in GASES if g in set(summary.gas)]:
        s = summary[(summary.gas == gas) & summary.method.isin(show)].copy()
        s['cell'] = s.apply(lambda r: f"{r.r2_mean:.3f} [{r.r2_ci_lo:.2f},{r.r2_ci_hi:.2f}]"
                            if r.n_seeds > 1 else f"{r.r2_mean:.3f}", axis=1)
        tab = s.pivot(index='n_active', columns='method', values='cell')
        print(f"\n{gas}: test R2, mean [95% CI] over seeds")
        print(tab.reindex(columns=[m for m in show if m in tab.columns]).to_string())
        d = diffs[(diffs.gas == gas) & diffs.method.isin(['ensemble', 'evidential', 'random + offset'])]
        for _, r in d.iterrows():
            print(f"  {r.method:16s} minus random, N={r.n_active:2d}: dR2 = {r.dr2_mean:+.3f} "
                  f"[{r.dr2_ci_lo:+.3f}, {r.dr2_ci_hi:+.3f}]  (n={r.n_pairs})")
    print(f"\nTables written to {outdir}")


if __name__ == '__main__':
    main()
