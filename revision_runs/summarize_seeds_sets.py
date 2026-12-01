#!/usr/bin/env python
# coding: utf-8
"""
Five-run held-out metrics for every descriptor set (Comment 2.3), from the Stampede3 seeds job
(tasks_seeds_sets.txt) and the runs that already existed.

The five runs of each set and held-out gas are seed 42 plus seeds 1-4:
  - Kinetic:                 the original run (reference/) and batch 1 seeds_Kinetic_<gas>_s1-4
  - Thermodynamic, Thermo + Kinetic, Full (corrected N2 Pc): seed 42 is batch 1 pc_<exp>_<gas>, or,
    for the three cases with a new search, its final run (gcmpnn_retune_*.tar.gz)
  - Electrostatics, OneHot:  the original run (reference/, no Pc in these sets)
  - seeds 1-4 of the last five sets: seeds_<exp>_<gas>_s<k> of the Stampede3 job
The original script seeds once at import and then runs the whole Optuna search before the final
training, so its seed-42 final run cannot be reproduced by a fresh seed-42 run. The rerun_*_s42 tasks
are therefore independent extra runs. They are reported next to the five-run range, not averaged in.

Usage:  python summarize_seeds_sets.py --results <revision_results> --seeds <revision_results/seeds_sets_JOBID>
Writes <results>/summary_seeds_sets/: descriptor_sets_5run.csv, per_run.csv, rerun_check.txt
"""
import argparse
import json
import os
import re
import tarfile

import numpy as np
import pandas as pd

from run_task import score

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
SETS = ['Thermodynamic', 'Kinetic', 'Thermo_and_Kinetic', 'Electrostatics', 'Full', 'OneHot']
NEW_SEARCH = {('Thermo_and_Kinetic', 'CH4'): 3600219, ('Full', 'O2'): 3600220, ('Full', 'CH4'): 3600221}
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ['r2', 'pearson_r', 'spearman_rho', 'mae', 'rmse', 'bias', 'calib_slope']


def original(exp, gas):
    d = pd.read_csv(os.path.join(HERE, 'reference', f'original_{exp}_test_{gas}_predictions.csv'))
    return score(d.y_true, d.y_pred)


def seed42(R, exp, gas):
    if exp in ('Kinetic', 'Electrostatics', 'OneHot'):
        return original(exp, gas), 'original'
    if (exp, gas) in NEW_SEARCH:
        tgz = os.path.join(R, f'gcmpnn_retune_{exp}_{gas}_{NEW_SEARCH[(exp, gas)]}.tar.gz')
        with tarfile.open(tgz) as t:
            return json.load(t.extractfile(f'retune_{exp}_{gas}/metrics.json'))['test'], 'new search'
    return json.load(open(os.path.join(R, 'batch1_3591468', f'pc_{exp}_{gas}', 'metrics.json')))['test'], 'pc'


def seed_k(R, S, exp, gas, k):
    d = (os.path.join(R, 'batch1_3591468', f'seeds_Kinetic_{gas}_s{k}') if exp == 'Kinetic'
         else os.path.join(S, f'seeds_{exp}_{gas}_s{k}'))
    assert os.path.exists(os.path.join(d, 'DONE')), d
    return json.load(open(os.path.join(d, 'metrics.json')))['test']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--seeds', required=True)
    a = p.parse_args()
    R, S = a.results, a.seeds
    out = os.path.join(R, 'summary_seeds_sets')
    os.makedirs(out, exist_ok=True)

    runs = []
    for exp in SETS:
        for gas in GASES:
            m, src = seed42(R, exp, gas)
            runs.append({'experiment': exp, 'test_gas': gas, 'seed': 42, 'source': src, **{k: m[k] for k in KEYS}, 'n_test': m['n']})
            for k in range(1, 5):
                m = seed_k(R, S, exp, gas, k)
                runs.append({'experiment': exp, 'test_gas': gas, 'seed': k, 'source': 'seed', **{k2: m[k2] for k2 in KEYS},
                             'n_test': m['n']})
    runs = pd.DataFrame(runs)
    runs.to_csv(os.path.join(out, 'per_run.csv'), index=False)

    g = runs.groupby(['experiment', 'test_gas'], sort=False)
    summ = g[KEYS].agg(['mean', 'std'])
    summ.columns = [f'{k}_{"sd" if s == "std" else s}' for k, s in summ.columns]
    summ.insert(0, 'n_runs', g.size())
    summ.insert(1, 'n_test', g.n_test.first())
    summ = summ.reset_index()
    summ.to_csv(os.path.join(out, 'descriptor_sets_5run.csv'), index=False)

    # Check: Kinetic must match summary/seeds_summary.csv
    ref = pd.read_csv(os.path.join(R, 'summary', 'seeds_summary.csv')).set_index('gas')
    kin = summ[summ.experiment == 'Kinetic'].set_index('test_gas')
    assert np.allclose(kin.loc[GASES, 'r2_mean'], ref.loc[GASES, 'r2_mean'], atol=1e-6)

    lines = ['Held-out R2, mean +/- SD over five runs (seed 42 + seeds 1-4); mean over the six gases at the right', '']
    lines.append(f'{"":20s}' + ''.join(f'{x:>15s}' for x in GASES) + f'{"mean":>8s}')
    for exp in SETS:
        x = summ[summ.experiment == exp].set_index('test_gas').loc[GASES]
        lines.append(f'{exp:20s}' + ''.join(f'{m:8.3f}±{s:.3f}'.rjust(15) for m, s in zip(x.r2_mean, x.r2_sd))
                     + f'{x.r2_mean.mean():8.3f}')
    lines += ['', 'MAE (log10 Barrer), five-run mean; mean over the six gases at the right', '']
    for exp in SETS:
        x = summ[summ.experiment == exp].set_index('test_gas').loc[GASES]
        lines.append(f'{exp:20s}' + ''.join(f'{m:15.3f}' for m in x.mae_mean) + f'{x.mae_mean.mean():8.3f}')
    lines += ['', 'Independent seed-42 reruns with the revision code (not in the means), against the five-run range', '']
    for exp in ['Electrostatics', 'OneHot']:
        for gas in GASES:
            r = json.load(open(os.path.join(S, f'rerun_{exp}_{gas}_s42', 'metrics.json')))['test']['r2']
            x = runs[(runs.experiment == exp) & (runs.test_gas == gas)].r2
            orig = x.iloc[0]
            inside = 'inside' if x.min() <= r <= x.max() else 'outside'
            lines.append(f'{exp:15s} {gas:4s} rerun {r:7.3f}   original {orig:7.3f}   five-run range '
                         f'{x.min():7.3f} to {x.max():7.3f} ({inside})')
    txt = '\n'.join(lines) + '\n'
    open(os.path.join(out, 'descriptor_sets_5run.txt'), 'w').write(txt)
    print(txt)
    nearest_gas_5run(R, summ, out)


ENTRY = re.compile(r'(\w+)->(\w+)\s+([+-]\d+\.\d+)/([+-]\d+\.\d+)')


def nearest_gas_5run(R, summ, out):
    """summary/nearest_gas_bias_R1.3.txt with the observed bias of the five descriptor sets and of
    d alone replaced by the five-run mean (same nearest gases and offsets; Vd alone stays a single run)."""
    s = summ.set_index(['experiment', 'test_gas'])
    dpc = pd.read_csv(os.path.join(R, 'summary_d_pc', 'd_pc_logo.csv'))
    d_only = dpc[dpc.gas_input == 'd only'].set_index('test_gas')
    lines, off, bias = [], [], []
    for line in open(os.path.join(R, 'summary', 'nearest_gas_bias_R1.3.txt')):
        if not ENTRY.search(line):
            continue
        name = line.split()[0]
        cells = []
        for test, near, o, b in ENTRY.findall(line):
            b = float(b)
            if (name, test) in s.index:
                b = s.loc[(name, test), 'bias_mean']
            elif name == 'Kinetic_d':
                b = d_only.loc[test, 'bias_mean']
            off.append(float(o))
            bias.append(b)
            cells.append(f'{test}->{near:4s}{float(o):+.2f}/{b:+.2f}')
        lines.append(f'{name:20s}' + '  '.join(cells))
    r = np.corrcoef(off, bias)[0, 1]
    lines += ['', f'Pearson r between (nearest-gas offset) and observed bias over {len(off)} cases: {r:.2f}',
              'Observed bias = five-run mean for the five descriptor sets, Kinetic and d alone; Vd alone is one run.']
    open(os.path.join(out, 'nearest_gas_bias_5run.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
