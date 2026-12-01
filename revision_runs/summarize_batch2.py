#!/usr/bin/env python
# coding: utf-8
"""
Summarize batch 2. Run it on an archive that also holds the batch 1 task folders
(both batches write into the same $SCRATCH/gcmpnn_revision).

Writes into --outdir:

  d_only_seeds.csv        Comments 1.3, 1.4: d only vs d + Vd on the held-out gases,
                          mean +/- SD over 5 runs each
  hydrocarbons_single.csv d only and Vd only vs d + Vd on the hydrocarbon test,
                          for all polymers, homopolymers and copolymers
  single_descriptor_thermo_elec.csv
                          Comment 1.3: each thermodynamic and electrostatic descriptor
                          alone vs its full set (Thermodynamic with the corrected N2 Pc)
  retune_comparison.csv   re-tuned vs saved hyperparameters: the three corrected-Pc
                          cases (Comment 3.2) and the d-only / Vd-only CO2 check

Usage:  python summarize_batch2.py --results /path/to/extracted/results
(extract the gcmpnn_retune_*.tar.gz archives into the same folder first)
"""

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_batch1 import GASES, OOD, METRICS, REF, score, logo_scores, task_csv, mean_sd  # noqa: E402

SINGLE = {'Thermodynamic': ['sigma', 'epsilon', 'omega', 'Tc', 'Pc'],
          'Electrostatics': ['q', 'alpha']}
SEEDS = [1, 2, 3, 4]
# Re-tuned case: the batch 1 task that used the saved hyperparameters
RETUNES = {('Thermo_and_Kinetic', 'CH4'): 'pc_Thermo_and_Kinetic_CH4',
           ('Full', 'O2'): 'pc_Full_O2',
           ('Full', 'CH4'): 'pc_Full_CH4',
           ('Kinetic_d', 'CO2'): 'single_Kinetic_d_CO2',
           ('Kinetic_Vd', 'CO2'): 'single_Kinetic_Vd_CO2'}


def finished(results, task_ids, name='test_predictions_with_smiles.csv'):
    return [f for f in (task_csv(results, t, name) for t in task_ids) if f]


def summarize(runs, **row):
    row['n_runs'] = len(runs)
    if runs:
        row['n_test'] = runs[0]['n']
        for m in METRICS:
            row[f'{m}_mean'], row[f'{m}_sd'] = mean_sd(runs, m)
    return row


def d_seeds_table(results):
    out = []
    for gas in GASES:
        files = {'d + Vd': [os.path.join(REF, f'original_Kinetic_test_{gas}_predictions.csv')]
                           + finished(results, [f'seeds_Kinetic_{gas}_s{s}' for s in SEEDS]),
                 'd only': finished(results, [f'single_Kinetic_d_{gas}']
                                    + [f'seeds_Kinetic_d_{gas}_s{s}' for s in SEEDS])}
        for label, fs in files.items():
            out.append(summarize([logo_scores(f) for f in fs], test_gas=gas, gas_input=label))
    return pd.DataFrame(out)


def hydrocarbon_table(results, extra=None):
    """extra: {label: [task ids]} of further six-gas runs to add to the comparison."""
    name = 'inference_predictions_all.csv'
    files = {'d + Vd': [os.path.join(REF, 'original_allsix_inference_predictions_all.csv')]
                       + finished(results, [f'seeds_allsix_Kinetic_s{s}' for s in SEEDS], name)}
    for exp, label in (('Kinetic_d', 'd only'), ('Kinetic_Vd', 'Vd only')):
        files[label] = finished(results, [f'seeds_allsix_{exp}_s{s}' for s in [42] + SEEDS], name)
    for label, ids in (extra or {}).items():
        files[label] = finished(results, ids, name)
    out = []
    for label, fs in files.items():
        frames = [pd.read_csv(f).dropna(subset=['y_true_log10', 'y_pred_log10']) for f in fs]
        for gas in OOD:
            for subset in ['all', 'homopolymer', 'copolymer']:
                runs = []
                for d in frames:
                    s = d[d['gas'] == gas]
                    if subset != 'all':
                        s = s[s['is_copolymer'] == ('Yes' if subset == 'copolymer' else 'No')]
                    if len(s) > 2:
                        runs.append(score(s['y_true_log10'], s['y_pred_log10']))
                if runs:
                    out.append(summarize(runs, gas=gas, subset=subset, gas_input=label))
    return pd.DataFrame(out)


def single_table(results):
    out = []
    for exp, keys in SINGLE.items():
        for gas in GASES:
            full = (task_csv(results, f'pc_Thermodynamic_{gas}') if exp == 'Thermodynamic'
                    else os.path.join(REF, f'original_Electrostatics_test_{gas}_predictions.csv'))
            cases = [('full set', full)] + [(k, task_csv(results, f'single_{exp}_{k}_{gas}'))
                                            for k in keys]
            for key, f in cases:
                if f:
                    s = logo_scores(f)
                    out.append({'set': exp, 'descriptor': key, 'test_gas': gas,
                                **{m: s[m] for m in METRICS}})
    return pd.DataFrame(out)


def retune_table(results):
    out = []
    for (exp, gas), fixed in RETUNES.items():
        row = {'experiment': exp, 'test_gas': gas}
        for label, task in (('saved', fixed), ('retuned', f'retune_{exp}_{gas}')):
            f = task_csv(results, task)
            if f:
                s = logo_scores(f)
                row.update({f'{m}_{label}': s[m] for m in ('r2', 'mae', 'bias')})
        bp = os.path.join(results, f'retune_{exp}_{gas}_study', f'{exp}_{gas}_best_params.json')
        if os.path.exists(bp):
            row['inner_mse_retuned'] = pd.read_json(bp, typ='series')['best_hpo_mse']
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='folder with the task subfolders')
    p.add_argument('--outdir', default=None, help='default: <results>/summary_batch2')
    a = p.parse_args()
    outdir = a.outdir or os.path.join(a.results, 'summary_batch2')
    os.makedirs(outdir, exist_ok=True)
    pd.set_option('display.width', 160)

    ds = d_seeds_table(a.results)
    ds.to_csv(os.path.join(outdir, 'd_only_seeds.csv'), index=False)
    print('\nComments 1.3, 1.4 - held-out gases, d only vs d + Vd (mean +/- SD over runs)')
    for _, r in ds.iterrows():
        if r.n_runs:
            print(f"  {r.test_gas:4s} {r.gas_input:7s} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
                  f"MAE={r.mae_mean:.3f}+/-{r.mae_sd:.3f}  bias={r.bias_mean:+.3f}+/-{r.bias_sd:.3f}")

    hc = hydrocarbon_table(a.results)
    hc.to_csv(os.path.join(outdir, 'hydrocarbons_single.csv'), index=False)
    print('\nHydrocarbon test, all polymers (mean +/- SD over runs)')
    for _, r in hc[hc.subset == 'all'].iterrows():
        print(f"  {r.gas:8s} {r.gas_input:7s} n={r.n_test:3d} runs={r.n_runs}  R2={r.r2_mean:.3f}+/-{r.r2_sd:.3f}  "
              f"MAE={r.mae_mean:.3f}+/-{r.mae_sd:.3f}  bias={r.bias_mean:+.3f}")

    st = single_table(a.results)
    st.to_csv(os.path.join(outdir, 'single_descriptor_thermo_elec.csv'), index=False)
    print('\nComment 1.3 - single thermodynamic and electrostatic descriptors')
    for metric in ['r2', 'bias']:
        tab = st.pivot_table(index=['set', 'descriptor'], columns='test_gas', values=metric,
                             sort=False).reindex(columns=GASES)
        print(f"\n{metric}\n" + tab.to_string(float_format='%.3f'))

    rt = retune_table(a.results)
    rt.to_csv(os.path.join(outdir, 'retune_comparison.csv'), index=False)
    print('\nRe-tuned vs saved hyperparameters (Comment 3.2 and the CO2 ablation check)')
    print(rt.to_string(index=False, float_format='%.3f'))
    print(f"\nTables written to {outdir}")


if __name__ == '__main__':
    main()
