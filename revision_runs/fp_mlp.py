#!/usr/bin/env python
# coding: utf-8
"""
Fingerprint-plus-gas baseline (Comment 3.4): GC-MPNN with the message-passing
polymer branch replaced by an MLP on a Morgan fingerprint of the repeat unit.

Everything else is the same as GC-MPNN, so the comparison isolates the
polymer representation:
  - gas encoder, fusion head, loss (MSE + L2 term) and l2_regularization()
    are copied from GasConditionedMPNN;
  - the polymer branch mirrors the MPNN block: an input projection, then K
    residual blocks x + dropout(relu(batchnorm(linear(x))));
  - same data, same parseable polymers, same target and gas-feature scaling;
  - same nested LOGO protocol: Optuna TPE (seed 42) and median pruner, the
    inner rotation over the five training gases as the objective, 75 trials,
    100 epochs (patience 15) per fold, then 500 epochs (patience 100 on the
    training loss) on the full pool before the single test on the held-out gas;
  - same search space, minus pooling (there is no graph to pool).

Fingerprint: Morgan, radius 2, 2048 bits (as in surrogate/new_model/Morgan_DNN).

Run through run_task.py:  --mode fpmlp --experiment Kinetic --test-gas CO2
"""

import json

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.preprocessing import StandardScaler

import gcmpnn_core as core

RDLogger.DisableLog('rdApp.*')
FP_RADIUS, FP_BITS = 2, 2048


class FingerprintGasModel(nn.Module):
    def __init__(self, fp_bits=FP_BITS, gas_features=2, hidden_dim=64, num_layers=3,
                 fusion_dim=128, l2_lambda=0.001, dropout=0.3):
        super().__init__()
        self.l2_lambda = l2_lambda
        self.fp_embedding = nn.Linear(fp_bits, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim)
                                     for _ in range(num_layers)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim)
                                          for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        # Gas encoder and fusion head as in GasConditionedMPNN
        self.gas_encoder = nn.Sequential(
            nn.Linear(gas_features, 64),  nn.ReLU(), nn.LayerNorm(64),
            nn.Dropout(dropout),
            nn.Linear(64, fusion_dim),    nn.ReLU(), nn.LayerNorm(fusion_dim))
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + fusion_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),                     nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),                      nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, fp, gas):
        x = F.relu(self.fp_embedding(fp))
        for lin, bn in zip(self.layers, self.batch_norms):
            x = x + self.dropout(F.relu(bn(lin(x))))
        return self.fusion(torch.cat([x, self.gas_encoder(gas)], dim=-1)).squeeze(-1)

    def l2_regularization(self):
        l2 = torch.tensor(0., device=next(self.parameters()).device)
        for p in self.parameters():
            l2 += torch.norm(p, 2)
        return self.l2_lambda * l2


def build_arrays(experiment, gases):
    """Rows in create_dataset() order, keeping only polymers RDKit can parse."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    cache, smiles, gas, fps, gfeat, y = {}, [], [], [], [], []
    for rec in core.create_dataset(experiment, gases):
        smi = rec['smiles']
        if smi not in cache:
            mol = Chem.MolFromSmiles(smi)
            cache[smi] = None if mol is None else gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        if cache[smi] is None:
            continue
        smiles.append(smi)
        gas.append(rec['gas'])
        fps.append(cache[smi])
        gfeat.append(rec['gas_features'])
        y.append(rec['permeability'])
    return (smiles, np.array(gas), np.vstack(fps),
            np.vstack(gfeat).astype(np.float32), np.array(y, dtype=np.float64))


def scaled_tensors(X_fp, X_gas, y, train, evals):
    """Fit gas and target scalers on the training rows, as in GC-MPNN."""
    gas_sc = StandardScaler().fit(X_gas[train])
    y_sc = StandardScaler().fit(y[train].reshape(-1, 1))

    def pack(idx):
        return (torch.tensor(X_fp[idx], device=core.device),
                torch.tensor(gas_sc.transform(X_gas[idx]), dtype=torch.float32, device=core.device),
                torch.tensor(y_sc.transform(y[idx].reshape(-1, 1)).ravel(),
                             dtype=torch.float32, device=core.device))
    return pack(train), [pack(e) for e in evals], y_sc


def train_epoch(model, data, batch_size, optimizer, scheduler):
    model.train()
    fp, gas, y = data
    perm = torch.randperm(len(y)).to(y.device)
    batches = [perm[i:i + batch_size] for i in range(0, len(y), batch_size)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches = batches[:-1]   # BatchNorm needs more than one sample per batch
    total = 0.0
    for b in batches:
        optimizer.zero_grad()
        loss = F.mse_loss(model(fp[b], gas[b]), y[b]) + model.l2_regularization()
        loss.backward()
        optimizer.step()
        total += loss.item()
    scheduler.step()
    return total / len(batches)


@torch.no_grad()
def predict(model, data):
    model.eval()
    fp, gas, _ = data
    return torch.cat([model(fp[i:i + 1024], gas[i:i + 1024])
                      for i in range(0, len(fp), 1024)]).cpu().numpy()


def make_model(hp, gas_dim):
    return FingerprintGasModel(gas_features=gas_dim, hidden_dim=hp['hidden_dim'],
                               num_layers=hp['num_layers'], fusion_dim=hp['fusion_dim'],
                               l2_lambda=hp['l2_lambda'], dropout=hp['dropout']).to(core.device)


def run_fold(arrays, train, val, hp, epochs, patience):
    """Best validation MSE (scaled targets), as run_training_fold() in GC-MPNN."""
    _, _, X_fp, X_gas, y = arrays
    tr, (va,), _ = scaled_tensors(X_fp, X_gas, y, train, [val])
    model = make_model(hp, X_gas.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=hp['learning_rate'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best, no_improve = float('inf'), 0
    for _ in range(epochs):
        train_epoch(model, tr, hp['batch_size'], optimizer, scheduler)
        mse = float(np.mean((predict(model, va) - va[2].cpu().numpy()) ** 2))
        if mse < best:
            best, no_improve = mse, 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break
    return best


def make_objective(arrays, pool):
    gas = arrays[1]

    def objective(trial):
        hp = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
            'l2_lambda':     trial.suggest_float('l2_lambda',     1e-4, 1e-2, log=True),
            'hidden_dim':    trial.suggest_categorical('hidden_dim', [32, 64, 128, 256, 512]),
            'num_layers':    trial.suggest_categorical('num_layers', [2, 3, 4, 5, 6, 7]),
            'fusion_dim':    trial.suggest_categorical('fusion_dim', [16, 32, 64, 128, 256, 512]),
            'dropout':       trial.suggest_float('dropout', 0.01, 0.5),
            'batch_size':    trial.suggest_categorical('batch_size', [8, 16, 32, 64, 128]),
        }
        mses = []
        for step, val_gas in enumerate(pool):
            train = np.where(np.isin(gas, [g for g in pool if g != val_gas]))[0]
            val = np.where(gas == val_gas)[0]
            mses.append(run_fold(arrays, train, val, hp, core.HPO_EPOCHS, core.HPO_PATIENCE))
            trial.report(float(np.mean(mses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(mses))
    return objective


def run(a, score):
    """Nested-LOGO search, final training on the five pool gases, test on a.test_gas."""
    pool = [g for g in core.ALL_GASES if g != a.test_gas]
    arrays = build_arrays(a.experiment, core.ALL_GASES)
    smiles, gas, X_fp, X_gas, y = arrays
    test_idx = np.where(gas == a.test_gas)[0]
    pool_idx = np.where(gas != a.test_gas)[0]
    print(f"FP-MLP: {len(pool_idx)} pool rows ({'+'.join(pool)}), "
          f"{len(test_idx)} test rows ({a.test_gas}), {a.n_trials} trials")

    core.set_seeds(a.seed)
    study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42),
                                pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2,
                                                    interval_steps=1),
                                study_name=f"FPMLP_{a.test_gas}_nested_hpo")
    study.optimize(make_objective(arrays, pool), n_trials=a.n_trials, gc_after_trial=True)
    hp = study.best_params
    study.trials_dataframe().to_csv('FPMLP_optuna_trials.csv', index=False)
    with open('FPMLP_best_params.json', 'w') as f:
        json.dump({'params': hp, 'best_hpo_mse': float(study.best_value)}, f, indent=2)
    print(f"best mean inner val MSE {study.best_value:.4f}: {hp}")

    # Final training on the full pool, early stopping on the training loss
    tr, (te, tr_eval), y_sc = scaled_tensors(X_fp, X_gas, y, pool_idx, [test_idx, pool_idx])
    model = make_model(hp, X_gas.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=hp['learning_rate'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=core.FINAL_EPOCHS)
    best, best_state, no_improve = float('inf'), None, 0
    for epoch in range(core.FINAL_EPOCHS):
        loss = train_epoch(model, tr, hp['batch_size'], optimizer, scheduler)
        if loss < best:
            best, no_improve = loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= core.FINAL_PATIENCE:
            print(f"    Early stop at epoch {epoch+1}")
            break
    model.load_state_dict({k: v.to(core.device) for k, v in best_state.items()})

    inv = lambda v: y_sc.inverse_transform(v.reshape(-1, 1)).ravel()
    y_pred, y_true = inv(predict(model, te)), y[test_idx]
    tr_pred = inv(predict(model, tr_eval))
    pd.DataFrame({'smiles': [smiles[i] for i in test_idx], 'gas': a.test_gas,
                  'y_true': y_true, 'y_pred': y_pred, 'residual': y_pred - y_true}).to_csv(
        'test_predictions_with_smiles.csv', index=False)
    test_met = score(y_true, y_pred)
    print(f"    Test  {a.test_gas}: R2={test_met['r2']:.4f}  MAE={test_met['mae']:.4f}")
    return {'units': 'log10(Barrer) - 10 (raw dataset values)',
            'model': 'FP-MLP (Morgan r=2, 2048 bits) + GC-MPNN gas encoder and fusion head',
            'n_train_pool': int(len(pool_idx)),
            'test': test_met, 'train_pool': score(y[pool_idx], tr_pred),
            'best_params': hp, 'best_hpo_mse': float(study.best_value),
            'n_trials': a.n_trials}
