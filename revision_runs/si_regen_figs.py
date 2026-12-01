#!/usr/bin/env python
# coding: utf-8
"""
Regenerate SI Figures S1-S6 (search convergence), S7 (final training loss) and S8 (training and
test R2) with the corrected N2 critical pressure (Comment 3.2), using the original notebooks of
Figures/SI_figures/bayesian_opt/1 (S1.ipynb, S5.ipynb, S6.ipynb), run as written on a mirror
of their input folders.

In the mirror, the Kinetic, Electrostatic and one-hot folders are the original ones (these sets
have no Pc). For the Thermodynamic (v1.0), Full (v4.0_updated) and Thermo + Kinetic (v6.0)
folders, the final-training log is rebuilt from the corrected-Pc run of the revision (batch 1,
pc_<set>_<gas>; for the three cases with a new search, its final run), in the format the
notebooks read. The search history (S1-S6) is the original one, except for the three new
searches (Thermo + Kinetic with CH4 held out, Full with O2 and with CH4 held out).

Usage:  python si_regen_figs.py --bayes <Figures/SI_figures/bayesian_opt/1> --results <revision_results>
                                --mirror <dir> --out <dir>
"""
import argparse
import glob
import json
import os
import re
import shutil
import tarfile

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
PC_SETS = {'v1.0': 'Thermodynamic', 'v4.0_updated': 'Full', 'v6.0': 'Thermo_and_Kinetic'}
KEEP = ['v2.0', 'v3.0_updated', 'v5.0']
NEW_SEARCH = {('Thermo_and_Kinetic', 'CH4'): 3600219, ('Full', 'O2'): 3600220, ('Full', 'CH4'): 3600221}


def latest_out(folder):
    outs = glob.glob(os.path.join(folder, '*.out'))
    return max(outs, key=lambda p: max(int(n) for n in re.findall(r'\d+', os.path.basename(p))))


def run_files(R, exp, gas):
    """log.txt and metrics.json text of the corrected-Pc final run."""
    if (exp, gas) in NEW_SEARCH:
        job = NEW_SEARCH[(exp, gas)]
        with tarfile.open(os.path.join(R, f'gcmpnn_retune_{exp}_{gas}_{job}.tar.gz')) as t:
            log = t.extractfile(f'retune_{exp}_{gas}/log.txt').read().decode()
            met = json.load(t.extractfile(f'retune_{exp}_{gas}/metrics.json'))
            trials = t.extractfile(f'retune_{exp}_{gas}_study/{exp}_{gas}_optuna_trials.csv').read()
        return log, met, trials
    d = os.path.join(R, 'batch1_3591468', f'pc_{exp}_{gas}')
    return open(os.path.join(d, 'log.txt')).read(), json.load(open(os.path.join(d, 'metrics.json'))), None


def synthetic_out(log, met, gas):
    lines = [f'Stage 2 — Final Evaluation on {gas}  (test gas unlocked)']
    lines += [m.group(0) for m in re.finditer(r'Epoch\s+\d+\s+train_loss=[0-9eE+\-.]+', log)]
    te, tr = met['test'], met['train_pool']
    lines.append(f"    Test  {gas}: R²={te['r2']:.4f}  RMSE={te['rmse']:.4f}  MAE={te['mae']:.4f}")
    lines.append(f"    Train pool:   R²={tr['r2']:.4f}  RMSE={tr['rmse']:.4f}")
    return '\n'.join(lines) + '\n'


def build_mirror(B, R, M):
    if os.path.isdir(M):
        shutil.rmtree(M)
    for gas in GASES:
        for v in KEEP + list(PC_SETS):
            src, dst = os.path.join(B, gas, v), os.path.join(M, gas, v)
            os.makedirs(dst)
            for f in glob.glob(os.path.join(src, '*_optuna_trials.csv')) + \
                    glob.glob(os.path.join(src, '*_train_pool_predictions.csv')):
                shutil.copy(f, dst)
            if v in KEEP:
                shutil.copy(latest_out(src), dst)
                continue
            exp = PC_SETS[v]
            log, met, trials = run_files(R, exp, gas)
            open(os.path.join(dst, 'revision_99999999.out'), 'w').write(synthetic_out(log, met, gas))
            if trials is not None:
                for f in glob.glob(os.path.join(dst, '*_optuna_trials.csv')):
                    os.remove(f)
                open(os.path.join(dst, f'{exp}_optuna_trials.csv'), 'wb').write(trials)


def run_notebook(nb, M, out_dir):
    src = '\n'.join(''.join(c['source']) for c in json.load(open(nb))['cells'] if c['cell_type'] == 'code')
    src = re.sub(r"BASE_DIR\s*=\s*'\.'", f'BASE_DIR = {M!r}', src, count=1)
    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        exec(compile(src, nb, 'exec'), {'__name__': '__main__'})
    finally:
        os.chdir(cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bayes', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--mirror', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    M, out = os.path.abspath(a.mirror), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    build_mirror(a.bayes, a.results, M)
    for nb in ['S1.ipynb', 'S5.ipynb', 'S6.ipynb']:
        print('running', nb)
        run_notebook(os.path.join(a.bayes, nb), M, out)
    print('outputs:', sorted(os.listdir(out)))


if __name__ == '__main__':
    main()
