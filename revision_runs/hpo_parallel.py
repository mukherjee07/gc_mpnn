#!/usr/bin/env python
# coding: utf-8
"""
Re-run the Stage 1 hyperparameter search for one descriptor set and held-out
gas, with several worker processes sharing one Optuna study.

Used for the corrected-Pc cases that batch 1 flags (summarize_batch1.py) and for
the d-only and Vd-only held-out-CO2 check that the ablation result does not depend
on reusing the kinetic hyperparameters.
The objective (make_hpo_objective), its search space, the inner gas rotation,
the epochs and the median pruner are the original ones. The differences from
the original one-at-a-time search are:
  - K workers run trials at the same time and share the study through a
    journal file, so a search fits inside the 48 h limit and can resume;
  - each worker's TPE sampler has its own seed (42 + worker id) and uses
    constant_liar=True, so running workers do not propose the same point;
  - a worker stops once the study holds --n-trials finished trials, but the
    other workers finish the trial they are running, so a study can end with
    up to n_trials + NWORK - 1 trials (all are used when picking the best).

With --test-gas all6 it runs the search of hyper_opt/all_six_gases/gnn_logo_optuna.py
instead (the six-gas model for the hydrocarbon test): every one of the six gases is the
validation gas once, with that script's search space, its early-stopping patience of 20
and its log10 Barrer targets.

Usage (job_hpo.slurm runs these)
-----
python hpo_parallel.py worker   --experiment Full --test-gas N2 --n-trials 150 --study-dir DIR --worker-id 0
python hpo_parallel.py finalize --experiment Full --test-gas N2 --study-dir DIR
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import MaxTrialsCallback
from optuna.trial import TrialState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gcmpnn_core as core  # noqa: E402

FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)
SIX_GAS = 'all6'   # --test-gas value for the six-gas search (no gas held out)
LOGO_PATIENCE = core.HPO_PATIENCE   # 15, as in hyper_opt/gnn_logo_optuna.py
SIX_GAS_PATIENCE = 20               # as in hyper_opt/all_six_gases/gnn_logo_optuna.py


def make_allsix_objective(graphs_by_gas, feature_dim):
    """make_hpo_objective of hyper_opt/all_six_gases/gnn_logo_optuna.py: each of the six
    gases is the validation gas once, with that script's search space."""
    def objective(trial: optuna.Trial) -> float:
        hp = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-6, 1e-1, log=True),
            'l2_lambda':     trial.suggest_float('l2_lambda',     1e-5, 1e-1, log=True),
            'hidden_dim':    trial.suggest_categorical('hidden_dim',    [32, 64, 128, 256, 512]),
            'num_mp_layers': trial.suggest_categorical('num_mp_layers', [2, 3, 4, 5, 6, 7]),
            'fusion_dim':    trial.suggest_categorical('fusion_dim',    [16, 32, 64, 128, 256, 512]),
            'dropout':       trial.suggest_float('dropout',       0.001, 0.75),
            'pooling':       trial.suggest_categorical('pooling', ['mean', 'attention', 'sum']),
            'batch_size':    trial.suggest_categorical('batch_size', [4, 8, 16, 32, 64, 128, 256]),
        }
        rotation_mses = []
        for step, val_gas in enumerate(core.ALL_GASES):
            val_raw = graphs_by_gas.get(val_gas, [])
            train_raw = [g for name in core.ALL_GASES if name != val_gas
                         for g in graphs_by_gas.get(name, [])]
            if not val_raw or not train_raw:
                continue
            try:
                rotation_mses.append(core.run_training_fold(
                    train_raw, val_raw, feature_dim, hp,
                    max_epochs=core.HPO_EPOCHS, patience=core.HPO_PATIENCE))
            except Exception as e:
                raise optuna.TrialPruned(f"Fold {val_gas} failed: {e}")
            trial.report(float(np.mean(rotation_mses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned(
                    f"Pruned after {val_gas} (mean MSE={np.mean(rotation_mses):.4f})")
        return float(np.mean(rotation_mses))

    return objective


def open_study(a, worker_id=0):
    os.makedirs(a.study_dir, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(os.path.join(a.study_dir, 'journal.log')))
    name = f"{a.experiment}_{a.test_gas}_nested_hpo"
    for attempt in range(10):
        try:
            return optuna.create_study(
                direction='minimize',
                sampler=TPESampler(seed=42 + worker_id, constant_liar=True),
                pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2, interval_steps=1),
                study_name=name, storage=storage, load_if_exists=True)
        except optuna.exceptions.DuplicatedStudyError:
            time.sleep(1 + attempt)   # another worker is creating it
    raise RuntimeError('could not open the study')


def n_finished(study):
    return len(study.get_trials(deepcopy=False, states=FINISHED))


def worker(a):
    core.load_data(a.data)
    six_gas = a.test_gas == SIX_GAS
    core.TEST_GAS = None if six_gas else a.test_gas
    core.TRAINING_POOL = [g for g in core.ALL_GASES if g != a.test_gas]
    core.HPO_PATIENCE = SIX_GAS_PATIENCE if six_gas else LOGO_PATIENCE
    if a.hpo_epochs is not None:
        core.HPO_EPOCHS = a.hpo_epochs
    feature_dim = core.EXPERIMENT_CONFIGS[a.experiment]['feature_dim']

    records = core.create_dataset(a.experiment, core.TRAINING_POOL)
    if six_gas:
        for r in records:
            r['permeability'] += 10.0   # log10 Barrer, as in hyper_opt/all_six_gases
    pool_graphs = core.build_pyg_dataset(records)
    graphs_by_gas = {}
    for g in pool_graphs:
        graphs_by_gas.setdefault(g.gas_name, []).append(g)

    core.set_seeds(42 + a.worker_id)
    study = open_study(a, a.worker_id)
    print(f"worker {a.worker_id}: {a.experiment}, test gas {a.test_gas} locked away, "
          f"pool {core.TRAINING_POOL}, {n_finished(study)}/{a.n_trials} trials already finished")
    if n_finished(study) >= a.n_trials:
        return
    objective = (make_allsix_objective if six_gas else core.make_hpo_objective)(
        graphs_by_gas, feature_dim)
    study.optimize(objective,
                   callbacks=[MaxTrialsCallback(a.n_trials, states=FINISHED)],
                   gc_after_trial=True)
    print(f"worker {a.worker_id} done: {n_finished(study)} trials finished in the study")


def cleanup(a):
    """Mark trials left RUNNING by a killed job as FAIL, so that TPE's constant liar does
    not keep treating them as bad points after a resume. Run once, before any worker."""
    study = open_study(a)
    stale = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    for t in stale:
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
    print(f"marked {len(stale)} stale running trial(s) as failed")


def finalize(a):
    study = open_study(a)
    best = study.best_trial
    n_complete = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    n_pruned = len(study.get_trials(deepcopy=False, states=(TrialState.PRUNED,)))
    params = {k: (float(v) if isinstance(v, (np.floating, float)) else v)
              for k, v in best.params.items()}
    out = os.path.join(a.study_dir, f"{a.experiment}_{a.test_gas}_best_params.json")
    with open(out, 'w') as f:
        json.dump({'params': params, 'best_hpo_mse': float(best.value),
                   'experiment': a.experiment, 'test_gas': a.test_gas,
                   'n_complete': n_complete, 'n_pruned': n_pruned,
                   'search': 'parallel TPE (constant liar), original objective and search space'},
                  f, indent=2)
    study.trials_dataframe().to_csv(
        os.path.join(a.study_dir, f"{a.experiment}_{a.test_gas}_optuna_trials.csv"), index=False)
    print(f"best mean inner val MSE {best.value:.6f}  ({n_complete} complete, {n_pruned} pruned)")
    print(f"best params: {params}")
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['cleanup', 'worker', 'finalize'])
    p.add_argument('--experiment', required=True, choices=sorted(core.EXPERIMENT_CONFIGS))
    p.add_argument('--test-gas', required=True, choices=core.ALL_GASES + [SIX_GAS],
                   help=f'held-out gas, or {SIX_GAS} for the six-gas search')
    p.add_argument('--study-dir', required=True)
    p.add_argument('--n-trials', type=int, default=75)
    p.add_argument('--worker-id', type=int, default=0)
    p.add_argument('--data', default=os.path.join(
        HERE, 'data', 'Gas_permeability_solubility_diffusivity_wide.csv'))
    p.add_argument('--hpo-epochs', type=int, default=None,
                   help='override HPO_EPOCHS (smoke tests only)')
    a = p.parse_args()
    a.study_dir, a.data = os.path.abspath(a.study_dir), os.path.abspath(a.data)
    {'cleanup': cleanup, 'worker': worker, 'finalize': finalize}[a.command](a)


if __name__ == '__main__':
    main()
