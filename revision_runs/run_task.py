#!/usr/bin/env python
# coding: utf-8
"""
Run one GC-MPNN revision task with saved hyperparameters (no Optuna stage).

Modes
-----
logo   : train on the five non-test gases and evaluate on --test-gas.
         This is Stage 2 of hyper_opt/gnn_logo_optuna.py, unchanged
         (final_evaluation is called as is).
allsix : train on all six gases in log10 Barrer (the +10 offset of
         hyper_opt/all_six_gases) and evaluate on the MSA hydrocarbon set
         with final_test/final_test_evaluation.py, unchanged.
fpmlp  : fingerprint-plus-gas baseline (fp_mlp.py): its own nested-LOGO
         search, then the final training and the test on --test-gas.
al     : active learning (Comment 3.8). For each --seed, the held-out gas is
         split once into a fixed test subset (--al-test-frac) and an
         acquisition pool. --n-active pool samples are added to the five
         training gases (random order, or highest ensemble / evidential
         uncertainty first), the model is retrained with the saved
         hyperparameters and scored on the fixed test subset. Every strategy
         and budget with the same seed shares the split, and budgets are nested.

Every task writes into --outdir: the original prediction CSVs, a copy of the
test predictions with SMILES, metrics.json, and DONE when it finishes.

Example
-------
python run_task.py --mode logo --experiment Kinetic --test-gas CO2 \
    --params params/Kinetic_CO2.json --seed 1 --outdir runs/seeds_Kinetic_CO2_s1
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from rdkit import Chem
from scipy.stats import pearsonr, spearmanr
from torch_geometric.loader import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gcmpnn_core as core  # noqa: E402

OOD_GASES = ['C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10']
# Critical pressures (bar) of the hydrocarbons, from the descriptor table in the manuscript
# (final_test_evaluation.py carries only d and Vd for them)
HYDROCARBON_PC = {'C2H4': 50.41, 'C2H6': 48.72, 'C3H6': 45.55, 'C3H8': 42.51, 'n-C4H10': 37.96}
# Descriptor sets whose hydrocarbon features run_allsix can build
ALLSIX_EXPERIMENTS = ('Kinetic', 'Kinetic_d', 'Kinetic_Vd', 'Kinetic_d_Pc')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['logo', 'allsix', 'fpmlp', 'al'], required=True)
    p.add_argument('--experiment', required=True,
                   choices=sorted(core.EXPERIMENT_CONFIGS))
    p.add_argument('--test-gas', choices=core.ALL_GASES,
                   help='held-out gas (logo and fpmlp modes)')
    p.add_argument('--params', help='best-params JSON (logo and allsix modes)')
    p.add_argument('--n-trials', type=int, default=75, help='search trials (fpmlp mode)')
    p.add_argument('--strategy', choices=['random', 'ensemble', 'evidential'],
                   help='acquisition strategy (al mode)')
    p.add_argument('--n-active', type=int, help='held-out-gas samples to add (al mode)')
    p.add_argument('--al-test-frac', type=float, default=0.3,
                   help='fraction of the held-out gas kept as the fixed test subset (al mode)')
    p.add_argument('--uncertainty', default=None,
                   help='uncertainty scores (al mode); default '
                        'reference/uncertainty/<strategy>_<gas>.csv')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outdir', required=True)
    p.add_argument('--data', default=os.path.join(
        HERE, 'data', 'Gas_permeability_solubility_diffusivity_wide.csv'))
    p.add_argument('--msa', default=os.path.join(HERE, 'data', 'new_test_set.csv'))
    p.add_argument('--epochs', type=int, default=None,
                   help='override FINAL_EPOCHS (smoke tests only)')
    p.add_argument('--hpo-epochs', type=int, default=None,
                   help='override HPO_EPOCHS (smoke tests only)')
    a = p.parse_args()
    if a.mode in ('logo', 'fpmlp', 'al') and not a.test_gas:
        p.error(f'--test-gas is required in {a.mode} mode')
    if a.mode in ('logo', 'allsix', 'al') and not a.params:
        p.error(f'--params is required in {a.mode} mode')
    if a.mode == 'allsix' and a.experiment not in ALLSIX_EXPERIMENTS:
        p.error(f'no hydrocarbon features for {a.experiment}; allsix mode supports '
                f'{", ".join(ALLSIX_EXPERIMENTS)}')
    if a.mode == 'al':
        if not a.strategy or a.n_active is None:
            p.error('--strategy and --n-active are required in al mode')
        if a.strategy != 'random':
            a.uncertainty = os.path.expandvars(a.uncertainty or os.path.join(
                HERE, 'reference', 'uncertainty', f'{a.strategy}_{a.test_gas}.csv'))
            if not os.path.exists(a.uncertainty):
                p.error(f'uncertainty file not found: {a.uncertainty}')
    for k in ('params', 'outdir', 'data', 'msa', 'uncertainty'):
        if getattr(a, k):
            # $RUN_ROOT etc. in a task line reach us unexpanded (xargs passes them as text)
            setattr(a, k, os.path.abspath(os.path.expandvars(getattr(a, k))))
    return a


def score(y_true, y_pred):
    """R2, Pearson r, Spearman rho, MAE, RMSE, signed bias and calibration fit."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    out = {'n': int(len(y_true)),
           'r2': float(1 - np.sum(res ** 2) / ss_tot) if ss_tot > 0 else float('nan'),
           'mae': float(np.mean(np.abs(res))),
           'rmse': float(np.sqrt(np.mean(res ** 2))),
           'bias': float(np.mean(res))}
    if len(y_true) > 2:
        out['pearson_r'] = float(pearsonr(y_true, y_pred)[0])
        out['spearman_rho'] = float(spearmanr(y_true, y_pred)[0])
        # Calibration: regress y_true on y_pred (slope 1, intercept 0 = calibrated)
        slope, intercept = np.polyfit(y_pred, y_true, 1)
        out['calib_slope'], out['calib_intercept'] = float(slope), float(intercept)
    return out


def run_logo(a, hp, feature_dim):
    pool_gases = [g for g in core.ALL_GASES if g != a.test_gas]
    pool_graphs = core.build_pyg_dataset(core.create_dataset(a.experiment, pool_gases))
    test_records = core.create_dataset(a.experiment, [a.test_gas])
    test_graphs = core.build_pyg_dataset(test_records)
    # build_pyg_dataset drops records whose SMILES RDKit cannot parse
    test_smiles = [r['smiles'] for r in test_records
                   if Chem.MolFromSmiles(r['smiles']) is not None]
    assert len(test_smiles) == len(test_graphs)

    core.TEST_GAS = a.test_gas
    core.set_seeds(a.seed)
    y_true, y_pred, test_met, train_met = core.final_evaluation(
        pool_graphs, test_graphs, feature_dim, hp, a.experiment)

    pd.DataFrame({'smiles': test_smiles, 'gas': a.test_gas,
                  'y_true': y_true, 'y_pred': y_pred,
                  'residual': y_pred - y_true}).to_csv(
        'test_predictions_with_smiles.csv', index=False)
    return {'units': 'log10(Barrer) - 10 (raw dataset values)',
            'n_train_pool': len(pool_graphs),
            'test': score(y_true, y_pred),
            'train_pool': train_met}


def al_split(n, seed, test_frac):
    """Fixed test subset and acquisition pool for one seed. The pool is returned in
    random order, so the random strategy takes its first N (nested budgets)."""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_frac * n))
    return np.sort(perm[:n_test]), perm[n_test:]


def al_select(strategy, pool, n_active, uncertainty=None):
    """Pool samples to label: in random order, or highest uncertainty first."""
    if strategy == 'random':
        return pool[:n_active]
    return pool[np.argsort(-uncertainty[pool], kind='stable')[:n_active]]


def run_al(a, hp, feature_dim):
    pool_gases = [g for g in core.ALL_GASES if g != a.test_gas]
    train_graphs = core.build_pyg_dataset(core.create_dataset(a.experiment, pool_gases))
    target_records = core.create_dataset(a.experiment, [a.test_gas])
    target = core.build_pyg_dataset(target_records)
    smiles = [r['smiles'] for r in target_records if Chem.MolFromSmiles(r['smiles']) is not None]
    assert len(smiles) == len(target)
    y = np.array([g.y.item() for g in target])

    uncertainty = None
    if a.strategy != 'random':
        u = pd.read_csv(a.uncertainty)
        # Rows follow the held-out-gas test order of the LOGO runs
        assert len(u) == len(y) and np.allclose(u['y_true'], y, atol=1e-4), \
            f'{a.uncertainty} does not match the {a.test_gas} samples'
        uncertainty = u['uncertainty'].to_numpy()

    test_idx, pool = al_split(len(target), a.seed, a.al_test_frac)
    picked = al_select(a.strategy, pool, a.n_active, uncertainty)
    print(f"Split: {len(test_idx)} fixed test, {len(pool)} pool, {len(picked)} acquired "
          f"({a.strategy})")

    core.TEST_GAS = a.test_gas
    core.set_seeds(a.seed)
    y_true, y_pred, test_met, train_met = core.final_evaluation(
        train_graphs + [target[i] for i in picked], [target[i] for i in test_idx],
        feature_dim, hp, a.experiment)

    pd.DataFrame({'index': test_idx, 'smiles': [smiles[i] for i in test_idx],
                  'gas': a.test_gas, 'y_true': y_true, 'y_pred': y_pred,
                  'residual': y_pred - y_true}).to_csv(
        'test_predictions_with_smiles.csv', index=False)
    role = np.full(len(target), 'pool', dtype=object)
    role[test_idx], role[picked] = 'test', 'acquired'
    pd.DataFrame({'index': np.arange(len(target)), 'role': role, 'y_true': y,
                  'uncertainty': uncertainty if uncertainty is not None else np.nan}).to_csv(
        'al_split.csv', index=False)
    return {'units': 'log10(Barrer) - 10 (raw dataset values)',
            'strategy': a.strategy, 'n_active': a.n_active, 'al_test_frac': a.al_test_frac,
            'n_train': len(train_graphs) + len(picked), 'n_test': len(test_idx),
            'n_pool': len(pool), 'uncertainty_file': a.uncertainty and os.path.basename(a.uncertainty),
            'test': score(y_true, y_pred), 'train_pool': train_met}


def run_allsix(a, hp, feature_dim):
    # Same data, scaling and training loop as train_and_save() in
    # hyper_opt/all_six_gases/gnn_logo_optuna.py
    records = core.create_dataset(a.experiment, core.ALL_GASES)
    for r in records:
        r['permeability'] = r['permeability'] + 10.0   # log10 Barrer
    graphs = core.build_pyg_dataset(records)

    core.set_seeds(a.seed)
    train_y, _, y_sc = core.scale_targets(graphs, graphs[:1])
    train_sc, _, node_sc, edge_sc, gas_sc = core.standardize_features(train_y, train_y[:1])
    loader = DataLoader(train_sc, batch_size=hp['batch_size'], shuffle=True,
                        num_workers=core.NUM_WORKERS, pin_memory=core.PIN_MEMORY)
    model_config = {'node_features': 7, 'edge_features': 7, 'gas_features': feature_dim,
                    'hidden_dim': hp['hidden_dim'], 'num_mp_layers': hp['num_mp_layers'],
                    'fusion_dim': hp['fusion_dim'], 'l2_lambda': hp['l2_lambda'],
                    'dropout': hp['dropout'], 'pooling': hp['pooling']}
    model = core.GasConditionedMPNN(**model_config).to(core.device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=hp['learning_rate'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=core.FINAL_EPOCHS)

    best_loss, best_state, no_improve = float('inf'), None, 0
    for epoch in range(core.FINAL_EPOCHS):
        tr_loss = core.train_epoch(model, loader, criterion, optimizer, scheduler)
        if tr_loss < best_loss:
            best_loss = tr_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if (epoch + 1) % 100 == 0:
            print(f"    Epoch {epoch+1:>4}  train_loss={tr_loss:.4f}  best={best_loss:.4f}")
        if no_improve >= core.FINAL_PATIENCE:
            print(f"    Early stop at epoch {epoch+1}")
            break
    model.load_state_dict({k: v.to(core.device) for k, v in best_state.items()})

    tp, tt = core.evaluate(model, loader)
    train_met = score(y_sc.inverse_transform(tt.reshape(-1, 1)).flatten(),
                      y_sc.inverse_transform(tp.reshape(-1, 1)).flatten())

    torch.save({'model_state_dict': best_state, 'model_config': model_config,
                'node_scaler': node_sc, 'edge_scaler': edge_sc,
                'gas_scaler': gas_sc, 'target_scaler': y_sc,
                'experiment_name': a.experiment, 'gas_feature_dim': feature_dim,
                'gas_feature_desc': core.EXPERIMENT_CONFIGS[a.experiment]['description'],
                'trained_on_gases': core.ALL_GASES, 'train_r2': train_met['r2'],
                'seed': a.seed}, 'gc_mpnn_checkpoint.pt')

    # Hydrocarbon test with the published final-test script
    import final_test_evaluation as fte
    fte.CHECKPOINT_PATH = 'gc_mpnn_checkpoint.pt'
    fte.TEST_CSV = a.msa
    fte.OUTPUT_CSV = 'inference_predictions_all.csv'
    # The final-test script builds (d, Vd); a single-descriptor set uses one of them
    if a.experiment in ('Kinetic_d', 'Kinetic_Vd'):
        key = a.experiment.split('_')[1]
        fte.get_gas_features = lambda gas: np.array(
            [fte.GAS_PROPERTIES[gas][key]], dtype=np.float32)
    elif a.experiment == 'Kinetic_d_Pc':
        pc = {**{g: core.GAS_PROPERTIES[g]['Pc'] for g in core.ALL_GASES}, **HYDROCARBON_PC}
        fte.get_gas_features = lambda gas: np.array(
            [fte.GAS_PROPERTIES[gas]['d'], pc[gas]], dtype=np.float32)
    fte.main()

    df = pd.read_csv('inference_predictions_all.csv')
    df = df.dropna(subset=['y_true_log10', 'y_pred_log10'])
    per_gas = {}
    for gas in OOD_GASES:
        s = df[df['gas'] == gas]
        if len(s) < 2:
            continue
        entry = {'all': score(s['y_true_log10'], s['y_pred_log10'])}
        for label, sub in (('homopolymer', s[s['is_copolymer'] == 'No']),
                           ('copolymer', s[s['is_copolymer'] == 'Yes'])):
            if len(sub) >= 2:
                entry[label] = score(sub['y_true_log10'], sub['y_pred_log10'])
        per_gas[gas] = entry
    return {'units': 'log10(Barrer)', 'n_train': len(graphs),
            'train': train_met, 'hydrocarbons': per_gas}


def main():
    a = parse_args()
    t0 = time.time()
    os.makedirs(a.outdir, exist_ok=True)
    hp = json.load(open(a.params))['params'] if a.params else None
    feature_dim = core.EXPERIMENT_CONFIGS[a.experiment]['feature_dim']
    if a.epochs is not None:
        core.FINAL_EPOCHS = a.epochs
    if a.hpo_epochs is not None:
        core.HPO_EPOCHS = a.hpo_epochs

    core.load_data(a.data)
    os.chdir(a.outdir)
    print(f"Task: mode={a.mode} experiment={a.experiment} test_gas={a.test_gas} "
          f"seed={a.seed} epochs={core.FINAL_EPOCHS} device={core.device}")
    print(f"Hyperparameters ({a.params}): {hp}")

    if a.mode == 'logo':
        results = run_logo(a, hp, feature_dim)
    elif a.mode == 'allsix':
        results = run_allsix(a, hp, feature_dim)
    elif a.mode == 'al':
        results = run_al(a, hp, feature_dim)
    else:
        import fp_mlp
        results = fp_mlp.run(a, score)
        hp = results['best_params']

    results.update({'mode': a.mode, 'experiment': a.experiment,
                    'test_gas': a.test_gas, 'seed': a.seed,
                    'params_file': os.path.basename(a.params) if a.params else None,
                    'hyperparameters': hp,
                    'final_epochs': core.FINAL_EPOCHS, 'device': str(core.device),
                    'n2_pc_bar': core.GAS_PROPERTIES['N2']['Pc'],
                    'wall_time_s': round(time.time() - t0, 1)})
    with open('metrics.json', 'w') as f:
        json.dump(results, f, indent=2)
    with open('DONE', 'w') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {results['wall_time_s']} s\n")
    print(f"Finished in {results['wall_time_s']} s")


if __name__ == '__main__':
    main()
