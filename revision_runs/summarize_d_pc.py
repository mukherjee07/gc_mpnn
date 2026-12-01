#!/usr/bin/env python
# coding: utf-8
"""
Summarize the d + Pc descriptor set (Kinetic_d_Pc).

Stage 1 = seven re-tune jobs (job_hpo.slurm Kinetic_d_Pc <gas> for the six held-out gases,
and ... all6 for the six-gas model); their final runs are seed 42. Stage 2 = seeds 1-4
(tasks_d_pc_seeds.txt). Run on a folder that also holds batch 1 and batch 2 (the Kinetic
and d-only comparisons). Writes into --outdir:

  d_pc_logo.csv          held-out gases: d + Pc vs d + Vd and d only (mean +/- SD over runs)
  d_pc_hydrocarbons.csv  hydrocarbon test: d + Pc vs d + Vd, d only and Vd only
  inner_validation.csv   best inner-validation MSE of each descriptor set and held-out gas.
                         This uses the training gases only, so it shows whether the
                         descriptor choice could have been made without the held-out gas.

Usage:  python summarize_d_pc.py --results /path/to/extracted/results
"""

import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_batch1 import GASES, REF, logo_scores  # noqa: E402
from summarize_batch2 import SEEDS, finished, summarize, hydrocarbon_table  # noqa: E402


def d_pc_logo(results):
    out = []
    for gas in GASES:
        runs = {'d + Pc': [f'retune_Kinetic_d_Pc_{gas}'] + [f'seeds_Kinetic_d_Pc_{gas}_s{s}' for s in SEEDS],
                'd only': [f'single_Kinetic_d_{gas}'] + [f'seeds_Kinetic_d_{gas}_s{s}' for s in SEEDS]}
        files = {k: finished(results, v) for k, v in runs.items()}
        files['d + Vd'] = ([os.path.join(REF, f'original_Kinetic_test_{gas}_predictions.csv')]
                           + finished(results, [f'seeds_Kinetic_{gas}_s{s}' for s in SEEDS]))
        for label in ['d + Vd', 'd only', 'd + Pc']:
            out.append(summarize([logo_scores(f) for f in files[label]], test_gas=gas, gas_input=label))
    return pd.DataFrame(out)


def d_pc_hydrocarbons(results):
    ids = ['retune_Kinetic_d_Pc_all6'] + [f'seeds_allsix_Kinetic_d_Pc_s{s}' for s in SEEDS]
    return hydrocarbon_table(results, {'d + Pc': ids})


def best_mse(path):
    return json.load(open(path)).get('best_hpo_mse') if os.path.exists(path) else None


def inner_validation(results):
    """Best inner-validation MSE (scaled targets) per descriptor set and held-out gas."""
    rows, old_pc = [], {}
    for gas in GASES + ['all6']:
        row, old_pc[gas] = {'test_gas': gas}, []
        if gas == 'all6':
            row['Kinetic'] = best_mse(os.path.join(HERE, 'params', 'all6_Kinetic.json'))
        else:
            for exp in ['Thermodynamic', 'Thermo_and_Kinetic', 'Full', 'Electrostatics', 'Kinetic']:
                retuned = os.path.join(results, f'retune_{exp}_{gas}_study', f'{exp}_{gas}_best_params.json')
                saved = os.path.join(HERE, 'params', f'{exp}_{gas}.json')
                row[exp] = best_mse(retuned) if os.path.exists(retuned) else best_mse(saved)
                # Thermodynamic, Thermo + Kinetic and Full were searched with the old N2 Pc
                # unless re-tuned (the N2 held-out searches never saw N2)
                if (exp in ('Thermodynamic', 'Thermo_and_Kinetic', 'Full')
                        and not os.path.exists(retuned) and gas != 'N2'):
                    old_pc[gas].append(exp)
            for exp in ['Kinetic_d', 'Kinetic_Vd']:
                row[exp] = best_mse(os.path.join(results, f'retune_{exp}_{gas}_study', f'{exp}_{gas}_best_params.json'))
        row['Kinetic_d_Pc'] = best_mse(os.path.join(results, f'retune_Kinetic_d_Pc_{gas}_study',
                                                    f'Kinetic_d_Pc_{gas}_best_params.json'))
        rows.append(row)
    t = pd.DataFrame(rows).set_index('test_gas').astype(float)
    # The lowest value among searches that used the corrected (or no) Pc
    t['lowest'] = [t.loc[g].drop(old_pc[g]).idxmin(skipna=True) for g in t.index]
    t['searched_with_old_Pc'] = [', '.join(old_pc[g]) for g in t.index]
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='folder with the task subfolders')
    p.add_argument('--outdir', default=None, help='default: <results>/summary_d_pc')
    a = p.parse_args()
    outdir = a.outdir or os.path.join(a.results, 'summary_d_pc')
    os.makedirs(outdir, exist_ok=True)
    pd.set_option('display.width', 180)

    lg = d_pc_logo(a.results)
    lg.to_csv(os.path.join(outdir, 'd_pc_logo.csv'), index=False)
    print('\nHeld-out gases (mean +/- SD over runs)')
    for _, r in lg.iterrows():
        if r.n_runs:
            print(f"  {r.test_gas:4s} {r.gas_input:7s} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
                  f"MAE={r.mae_mean:.3f}  bias={r.bias_mean:+.3f}")

    hc = d_pc_hydrocarbons(a.results)
    hc.to_csv(os.path.join(outdir, 'd_pc_hydrocarbons.csv'), index=False)
    print('\nHydrocarbon test, all polymers (mean +/- SD over runs)')
    for _, r in hc[hc.subset == 'all'].iterrows():
        print(f"  {r.gas:8s} {r.gas_input:7s} n={r.n_test:3d} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
              f"MAE={r.mae_mean:.3f}+/-{r.mae_sd:.3f}  bias={r.bias_mean:+.3f}")

    iv = inner_validation(a.results)
    iv.to_csv(os.path.join(outdir, 'inner_validation.csv'))
    print('\nBest inner-validation MSE (training gases only; lower is better)')
    print(iv.to_string(float_format='%.4f'))
    print(f"\nTables written to {outdir}")


if __name__ == '__main__':
    main()
