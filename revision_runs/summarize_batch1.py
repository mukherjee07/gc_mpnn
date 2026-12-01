#!/usr/bin/env python
# coding: utf-8
"""
Summarize batch 1 and decide which corrected-Pc cases need re-tuning.

Reads the task folders in --results (an extracted gcmpnn_revision_results_*.tar.gz)
and the original predictions in reference/, then writes into --outdir:

  seeds_summary.csv          Comment 2.3: mean +/- SD over the original run and the
                             extra seeds, per held-out gas (Table 3)
  seeds_hydrocarbons.csv     Comment 2.3: the same for the hydrocarbon test (Table 5),
                             for all polymers, homopolymers and copolymers
  pc_comparison.csv          Comment 3.2: original vs corrected-Pc R2 for the 18 cases,
                             with the re-tune decision
  polymer_only.csv           Comment 1.2: polymer-only ablation vs the kinetic model
  fp_mlp_baseline.csv        Comment 3.4: fingerprint-MLP baseline vs the kinetic model
  single_descriptor.csv      Comment 1.3 (if those optional tasks were run)

Re-tune rule: a corrected-Pc case is flagged when its R2 moved by more than
max(2 x SD, 0.05), where SD is the seed-to-seed SD of the kinetic R2 for the same
held-out gas (the closest available measure of run-to-run noise).

Usage:  python summarize_batch1.py --results /path/to/extracted/results
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference')
GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
OOD = ['C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10']
PC_SETS = ['Thermodynamic', 'Thermo_and_Kinetic', 'Full']
METRICS = ['r2', 'pearson_r', 'spearman_rho', 'mae', 'bias']


def score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_pred - y_true
    return {'n': len(y_true),
            'r2': 1 - np.sum(res ** 2) / np.sum((y_true - y_true.mean()) ** 2),
            'pearson_r': pearsonr(y_true, y_pred)[0],
            'spearman_rho': spearmanr(y_true, y_pred)[0],
            'mae': np.mean(np.abs(res)), 'bias': np.mean(res)}


def logo_scores(path):
    d = pd.read_csv(path)
    return score(d['y_true'], d['y_pred'])


def task_csv(results, task_id, name='test_predictions_with_smiles.csv'):
    f = os.path.join(results, task_id, name)
    return f if os.path.exists(os.path.join(results, task_id, 'DONE')) else None


def mean_sd(rows, key):
    v = np.array([r[key] for r in rows], float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)


def seeds_table(results):
    out, sd_r2 = [], {}
    for gas in GASES:
        runs = [logo_scores(os.path.join(REF, f'original_Kinetic_test_{gas}_predictions.csv'))]
        for f in sorted(glob.glob(os.path.join(results, f'seeds_Kinetic_{gas}_s*'))):
            csv = task_csv(results, os.path.basename(f))
            if csv:
                runs.append(logo_scores(csv))
        row = {'gas': gas, 'n_test': runs[0]['n'], 'n_runs': len(runs)}
        for m in METRICS:
            row[f'{m}_mean'], row[f'{m}_sd'] = mean_sd(runs, m)
        sd_r2[gas] = row['r2_sd']
        out.append(row)
    return pd.DataFrame(out), sd_r2


def hydrocarbon_table(results):
    frames = [pd.read_csv(os.path.join(REF, 'original_allsix_inference_predictions_all.csv'))]
    for f in sorted(glob.glob(os.path.join(results, 'seeds_allsix_Kinetic_s*'))):
        csv = task_csv(results, os.path.basename(f), 'inference_predictions_all.csv')
        if csv:
            frames.append(pd.read_csv(csv))
    out = []
    for gas in OOD:
        for subset in ['all', 'homopolymer', 'copolymer']:
            runs = []
            for d in frames:
                s = d[(d['gas'] == gas)].dropna(subset=['y_true_log10', 'y_pred_log10'])
                if subset != 'all':
                    s = s[s['is_copolymer'] == ('Yes' if subset == 'copolymer' else 'No')]
                if len(s) > 2:
                    runs.append(score(s['y_true_log10'], s['y_pred_log10']))
            if not runs:
                continue
            row = {'gas': gas, 'subset': subset, 'n_test': runs[0]['n'], 'n_runs': len(runs)}
            for m in METRICS:
                row[f'{m}_mean'], row[f'{m}_sd'] = mean_sd(runs, m)
            out.append(row)
    return pd.DataFrame(out)


def pc_table(results, sd_r2):
    out = []
    for exp in PC_SETS:
        for gas in GASES:
            orig = logo_scores(os.path.join(REF, f'original_{exp}_test_{gas}_predictions.csv'))
            csv = task_csv(results, f'pc_{exp}_{gas}')
            row = {'experiment': exp, 'test_gas': gas, 'r2_original': orig['r2']}
            if csv is None:
                row.update({'r2_corrected': np.nan, 'decision': 'missing'})
            else:
                new = logo_scores(csv)
                delta = new['r2'] - orig['r2']
                thr = max(2 * sd_r2[gas], 0.05) if np.isfinite(sd_r2[gas]) else 0.05
                row.update({'r2_corrected': new['r2'], 'delta_r2': delta,
                            'kinetic_seed_sd': sd_r2[gas], 'threshold': thr,
                            'mae_corrected': new['mae'], 'bias_corrected': new['bias'],
                            'decision': 're-tune' if abs(delta) > thr else 'keep settings'})
            out.append(row)
    return pd.DataFrame(out)


def ablation_table(results, prefix_by_label):
    out = []
    for gas in GASES:
        row = {'test_gas': gas,
               'r2_kinetic_original': logo_scores(
                   os.path.join(REF, f'original_Kinetic_test_{gas}_predictions.csv'))['r2']}
        for label, prefix in prefix_by_label.items():
            csv = task_csv(results, f'{prefix}_{gas}')
            if csv:
                s = logo_scores(csv)
                row.update({f'r2_{label}': s['r2'], f'pearson_{label}': s['pearson_r'],
                            f'mae_{label}': s['mae'], f'bias_{label}': s['bias']})
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='folder with the task subfolders')
    p.add_argument('--outdir', default=None, help='default: <results>/summary')
    a = p.parse_args()
    outdir = a.outdir or os.path.join(a.results, 'summary')
    os.makedirs(outdir, exist_ok=True)
    pd.set_option('display.width', 160)

    seeds, sd_r2 = seeds_table(a.results)
    seeds.to_csv(os.path.join(outdir, 'seeds_summary.csv'), index=False)
    print('\nComment 2.3 - kinetic model, held-out gases (mean +/- SD over runs)')
    for _, r in seeds.iterrows():
        print(f"  {r.gas:4s} n={r.n_test:4d} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
              f"r={r.pearson_r_mean:.3f}+/-{r.pearson_r_sd:.3f}  MAE={r.mae_mean:.3f}+/-{r.mae_sd:.3f}")

    hc = hydrocarbon_table(a.results)
    hc.to_csv(os.path.join(outdir, 'seeds_hydrocarbons.csv'), index=False)
    print('\nComment 2.3 - hydrocarbon test (all polymers)')
    for _, r in hc[hc.subset == 'all'].iterrows():
        print(f"  {r.gas:8s} n={r.n_test:3d} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
              f"r={r.pearson_r_mean:.3f}+/-{r.pearson_r_sd:.3f}")

    pc = pc_table(a.results, sd_r2)
    pc.to_csv(os.path.join(outdir, 'pc_comparison.csv'), index=False)
    print('\nComment 3.2 - corrected N2 Pc vs original')
    print(pc[['experiment', 'test_gas', 'r2_original', 'r2_corrected', 'delta_r2',
              'threshold', 'decision']].to_string(index=False, float_format='%.3f'))
    flagged = pc[pc.decision == 're-tune']
    if len(flagged):
        print('\nSubmit one re-tuning job per flagged case:')
        for _, r in flagged.iterrows():
            print(f"  sbatch job_hpo.slurm {r.experiment} {r.test_gas}")
    else:
        print('\nNo case needs re-tuning: keep the saved settings.')

    po = ablation_table(a.results, {'polymer_only': 'polyonly'})
    po.to_csv(os.path.join(outdir, 'polymer_only.csv'), index=False)
    print('\nComment 1.2 - polymer-only ablation')
    print(po.to_string(index=False, float_format='%.3f'))

    fp = ablation_table(a.results, {'fp_mlp': 'fpmlp_Kinetic'})
    fp.to_csv(os.path.join(outdir, 'fp_mlp_baseline.csv'), index=False)
    print('\nComment 3.4 - fingerprint-MLP baseline (same gas encoder and fusion head)')
    print(fp.to_string(index=False, float_format='%.3f'))

    if glob.glob(os.path.join(a.results, 'single_*')):
        sd = ablation_table(a.results, {'d_only': 'single_Kinetic_d', 'vd_only': 'single_Kinetic_Vd'})
        sd.to_csv(os.path.join(outdir, 'single_descriptor.csv'), index=False)
        print('\nComment 1.3 - single kinetic descriptor')
        print(sd.to_string(index=False, float_format='%.3f'))
    print(f"\nTables written to {outdir}")


if __name__ == '__main__':
    main()
