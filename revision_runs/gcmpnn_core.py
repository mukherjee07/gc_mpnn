#!/usr/bin/env python
# coding: utf-8
"""
GC-MPNN model and training code for the revision runs.

The functions and classes below the marked line are copied unchanged from
hyper_opt/gnn_logo_optuna.py (github.com/mukherjee07/gc_mpnn), the code behind
every leave-one-gas-out result in the manuscript. Only the module-level
settings above that line differ from the original script:
  - GAS_PROPERTIES: N2 critical pressure corrected from 63.14 to 33.98 bar
  - NUM_WORKERS = 0, so several runs can share one GPU without
    oversubscribing CPU cores
  - TEST_GAS and TRAINING_POOL are set by run_task.py / hpo_parallel.py
    instead of at the top of the file
  - EXPERIMENT_CONFIGS adds the ablations PolymerOnly, Kinetic_d, Kinetic_Vd
  - load_data() replaces the module-level CSV read
"""

import pandas as pd
import numpy as np
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.nn import (MessagePassing, global_mean_pool,
                                 global_add_pool, GlobalAttention)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
import optuna
import warnings

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# DEVICE
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

NUM_WORKERS = 0
PIN_MEMORY  = device.type == 'cuda'

# KEY SETTINGS (TEST_GAS and TRAINING_POOL are set by the calling script)
TEST_GAS        = None
HPO_EPOCHS      = 100     # epochs per inner rotation fold
HPO_PATIENCE    = 15
FINAL_EPOCHS    = 500     # epochs for Stage 2 final training
FINAL_PATIENCE  = 100

ALL_GASES     = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
TRAINING_POOL = None

# GAS PROPERTIES (as in the repository, with the N2 critical pressure corrected)
GAS_PROPERTIES = {
    'He':  {'sigma': 2.551, 'epsilon':  10.2,  'omega': -0.383, 'Tc':   5.2, 'Pc':  2.28, 'd': 2.6,  'Vd':  2.67, 'q': 0.0,   'alpha': 0.208},
    'H2':  {'sigma': 2.827, 'epsilon':  59.7,  'omega': -0.265, 'Tc':  33.2, 'Pc': 13.00, 'd': 2.89, 'Vd':  6.12, 'q': 0.0,   'alpha': 0.787},
    'N2':  {'sigma': 3.798, 'epsilon':  71.4,  'omega':  0.037, 'Tc': 126.2, 'Pc': 33.98, 'd': 3.64, 'Vd': 18.5,  'q': 0.964, 'alpha': 1.710},
    'O2':  {'sigma': 3.467, 'epsilon': 106.7,  'omega':  0.022, 'Tc': 154.6, 'Pc': 50.43, 'd': 3.46, 'Vd': 16.3,  'q': 0.226, 'alpha': 1.562},
    'CH4': {'sigma': 3.758, 'epsilon': 148.6,  'omega':  0.011, 'Tc': 190.6, 'Pc': 46.1,  'd': 3.8,  'Vd': 24.42, 'q': 0.0,   'alpha': 2.448},
    'CO2': {'sigma': 3.941, 'epsilon': 195.2,  'omega':  0.253, 'Tc': 304.1, 'Pc': 73.80, 'd': 3.3,  'Vd': 26.9,  'q': 0.70,  'alpha': 2.507},
}


# Ablation features (new for the revision)
def get_gas_features_none(g):
    # Constant input: the gas encoder sees no information about the gas
    return np.array([0.0], dtype=np.float32)


def get_gas_features_d_only(g):
    return np.array([GAS_PROPERTIES[g]['d']], dtype=np.float32)


def get_gas_features_vd_only(g):
    return np.array([GAS_PROPERTIES[g]['Vd']], dtype=np.float32)


def get_gas_features_d_pc(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['d'], p['Pc']], dtype=np.float32)


def single_descriptor(key):
    """Feature function that returns one descriptor from GAS_PROPERTIES."""
    def features(g):
        return np.array([GAS_PROPERTIES[g][key]], dtype=np.float32)
    return features


smiles    = None
p_exp_map = None


def load_data(csv_path):
    """Read the wide dataset into the module globals used by create_dataset()."""
    global smiles, p_exp_map
    pol_sd = pd.read_csv(csv_path)
    smiles = pol_sd['smiles_string']
    p_exp_map = {
        'CH4': pol_sd['p_exp_CH4'], 'CO2': pol_sd['p_exp_CO2'],
        'H2':  pol_sd['p_exp_H2'],  'N2':  pol_sd['p_exp_N2'],
        'O2':  pol_sd['p_exp_O2'],  'He':  pol_sd['p_exp_He'],
    }


# ---------------------------------------------------------------------------
# Copied unchanged from hyper_opt/gnn_logo_optuna.py
# ---------------------------------------------------------------------------

def set_seeds(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_gas_features_thermodynamic(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['sigma'], p['epsilon'], p['omega'], p['Tc'], p['Pc']], dtype=np.float32)


def get_gas_features_kinetic(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['d'], p['Vd']], dtype=np.float32)


def get_gas_features_electrostatics(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['q'], p['alpha']], dtype=np.float32)


def get_gas_features_thermo_and_kinetic(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['sigma'], p['epsilon'], p['omega'],
                     p['Tc'], p['Pc'], p['d'], p['Vd']], dtype=np.float32)


def get_gas_features_full(g):
    p = GAS_PROPERTIES[g]
    return np.array([p['sigma'], p['epsilon'], p['omega'],
                     p['Tc'], p['Pc'], p['d'], p['Vd'],
                     p['q'], p['alpha']], dtype=np.float32)


def get_gas_features_onehot(g):
    idx = {'He': 0, 'H2': 1, 'N2': 2, 'O2': 3, 'CH4': 4, 'CO2': 5}
    v = np.zeros(6, dtype=np.float32)
    if g in idx:
        v[idx[g]] = 1.0
    return v


def create_dataset(experiment_name, gas_subset=None):
    if gas_subset is None:
        gas_subset = ALL_GASES
    feat_fn = EXPERIMENT_CONFIGS[experiment_name]['feature_func']
    records = []
    for idx in range(len(smiles)):
        smi = smiles.iloc[idx]
        for gas in gas_subset:
            perm = p_exp_map[gas].iloc[idx]
            if not np.isnan(perm):
                records.append({
                    'smiles': smi, 'gas': gas,
                    'permeability': perm,
                    'gas_features': feat_fn(gas),
                })
    return records


def smiles_to_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    node_features = []
    for atom in mol.GetAtoms():
        node_features.append([
            atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
            atom.GetHybridization().real, int(atom.GetIsAromatic()),
            atom.GetTotalNumHs(), atom.GetNumImplicitHs(),
        ])
    x = torch.tensor(node_features, dtype=torch.float)
    edge_indices, edge_features = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.extend([[i, j], [j, i]])
        ef = [
            int(bond.GetBondType() == Chem.BondType.SINGLE),
            int(bond.GetBondType() == Chem.BondType.DOUBLE),
            int(bond.GetBondType() == Chem.BondType.TRIPLE),
            int(bond.GetBondType() == Chem.BondType.AROMATIC),
            int(bond.GetIsConjugated()), int(bond.IsInRing()),
            int(bond.GetBondType() == Chem.BondType.SINGLE and
                not bond.IsInRing() and
                bond.GetBeginAtom().GetDegree() > 1 and
                bond.GetEndAtom().GetDegree() > 1),
        ]
        edge_features.extend([ef, ef])
    if len(edge_indices) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr  = torch.zeros((0, 7), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_features, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def build_pyg_dataset(records):
    dataset = []
    for rec in records:
        g = smiles_to_graph(rec['smiles'])
        if g is None:
            continue
        g.gas_features = torch.tensor(
            rec['gas_features'], dtype=torch.float).unsqueeze(0)
        g.y        = torch.tensor([rec['permeability']], dtype=torch.float)
        g.gas_name = rec['gas']
        dataset.append(g)
    return dataset


def standardize_features(train_graphs, val_graphs):
    node_sc = StandardScaler()
    edge_sc = StandardScaler()
    gas_sc  = StandardScaler()
    node_sc.fit(np.vstack([g.x.numpy() for g in train_graphs]))
    gas_sc.fit(np.array([g.gas_features.squeeze(0).numpy() for g in train_graphs]))
    edge_data = [g.edge_attr.numpy() for g in train_graphs if g.edge_attr.shape[0] > 0]
    if edge_data:
        edge_sc.fit(np.vstack(edge_data))

    def scale(graphs):
        out = []
        for g in graphs:
            gc = g.clone()
            gc.x = torch.tensor(node_sc.transform(g.x.numpy()), dtype=torch.float)
            gc.gas_features = torch.tensor(
                gas_sc.transform(g.gas_features.squeeze(0).numpy().reshape(1, -1)),
                dtype=torch.float)
            if g.edge_attr.shape[0] > 0 and edge_data:
                gc.edge_attr = torch.tensor(
                    edge_sc.transform(g.edge_attr.numpy()), dtype=torch.float)
            out.append(gc)
        return out

    return scale(train_graphs), scale(val_graphs), node_sc, edge_sc, gas_sc


def scale_targets(train_graphs, val_graphs):
    y_train = np.array([g.y.item() for g in train_graphs])
    y_val   = np.array([g.y.item() for g in val_graphs])
    y_sc    = StandardScaler()
    y_tr_sc = y_sc.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_vl_sc = y_sc.transform(y_val.reshape(-1, 1)).flatten()

    def apply(graphs, y_vals):
        out = []
        for i, g in enumerate(graphs):
            gc = g.clone()
            gc.y = torch.tensor([y_vals[i]], dtype=torch.float)
            out.append(gc)
        return out

    return apply(train_graphs, y_tr_sc), apply(val_graphs, y_vl_sc), y_sc


class MPNNLayer(MessagePassing):
    def __init__(self, in_ch, out_ch, edge_dim):
        super().__init__(aggr='add')
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_ch * 2 + edge_dim, out_ch), nn.ReLU(),
            nn.Linear(out_ch, out_ch))
        self.upd_mlp = nn.Sequential(
            nn.Linear(in_ch + out_ch, out_ch), nn.ReLU(),
            nn.Linear(out_ch, out_ch))

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.msg_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1))

    def update(self, aggr_out, x):
        return self.upd_mlp(torch.cat([x, aggr_out], dim=-1))


class GasConditionedMPNN(nn.Module):
    def __init__(self, node_features=7, edge_features=7, gas_features=7,
                 hidden_dim=64, num_mp_layers=3, fusion_dim=128,
                 l2_lambda=0.001, dropout=0.3, pooling='mean'):
        super().__init__()
        self.l2_lambda        = l2_lambda
        self.expected_gas_dim = gas_features
        self.pooling_type     = pooling
        self.node_embedding   = nn.Linear(node_features, hidden_dim)
        self.mp_layers   = nn.ModuleList([
            MPNNLayer(hidden_dim, hidden_dim, edge_features)
            for _ in range(num_mp_layers)])
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_mp_layers)])
        self.dropout = nn.Dropout(dropout)
        if pooling == 'attention':
            gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, 1))
            self.attention_pool = GlobalAttention(gate)
        self.gas_encoder = nn.Sequential(
            nn.Linear(gas_features, 64),  nn.ReLU(), nn.LayerNorm(64),
            nn.Dropout(dropout),
            nn.Linear(64, fusion_dim),    nn.ReLU(), nn.LayerNorm(fusion_dim))
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + fusion_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128),                     nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),                      nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch)
        gas_features = data.gas_features
        batch_size   = batch.max().item() + 1
        if gas_features.shape != (batch_size, self.expected_gas_dim):
            raise ValueError(f"gas_features shape {gas_features.shape} vs "
                             f"[{batch_size}, {self.expected_gas_dim}]")
        x = F.relu(self.node_embedding(x))
        for mp, bn in zip(self.mp_layers, self.batch_norms):
            x = x + self.dropout(F.relu(bn(mp(x, edge_index, edge_attr))))
        if self.pooling_type == 'mean':
            p_emb = global_mean_pool(x, batch)
        elif self.pooling_type == 'sum':
            p_emb = global_add_pool(x, batch)
        elif self.pooling_type == 'attention':
            p_emb = self.attention_pool(x, batch)
        else:
            p_emb = global_mean_pool(x, batch)
        g_emb    = self.gas_encoder(gas_features)
        combined = torch.cat([p_emb, g_emb], dim=-1)
        return self.fusion(combined).squeeze(-1)

    def l2_regularization(self):
        l2 = torch.tensor(0., device=next(self.parameters()).device)
        for p in self.parameters():
            l2 += torch.norm(p, 2)
        return self.l2_lambda * l2


def train_epoch(model, loader, criterion, optimizer, scheduler=None):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out  = model(data)
        loss = criterion(out, data.y) + model.l2_regularization()
        loss.backward()
        optimizer.step()
        total += loss.item()
    if scheduler is not None:
        scheduler.step()
    return total / len(loader)


def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            preds  .extend(model(data).cpu().numpy().tolist())
            targets.extend(data.y.cpu().numpy().tolist())
    return np.array(preds), np.array(targets)


def run_training_fold(train_raw, val_raw, feature_dim, hp,
                      max_epochs, patience):
    """Scale, train, return best val MSE (scaled). Used in Stage 1 rotation."""
    train_y, val_y, _ = scale_targets(train_raw, val_raw)
    train_sc, val_sc, _, _, _ = standardize_features(train_y, val_y)

    train_loader = DataLoader(train_sc, batch_size=hp['batch_size'],
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=PIN_MEMORY)
    val_loader   = DataLoader(val_sc,   batch_size=hp['batch_size'],
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=PIN_MEMORY)

    model = GasConditionedMPNN(
        node_features=7, edge_features=7, gas_features=feature_dim,
        hidden_dim=hp['hidden_dim'], num_mp_layers=hp['num_mp_layers'],
        fusion_dim=hp['fusion_dim'], l2_lambda=hp['l2_lambda'],
        dropout=hp['dropout'], pooling=hp['pooling'],
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=hp['learning_rate'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_mse = float('inf')
    best_state   = None
    no_improve   = 0

    for epoch in range(max_epochs):
        train_epoch(model, train_loader, criterion, optimizer, scheduler)
        vp, vt = evaluate(model, val_loader)
        val_mse = float(np.mean((vp - vt) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve  += 1
        if no_improve >= patience:
            break

    return best_val_mse


def make_hpo_objective(graphs_by_gas, feature_dim):
    """
    For each trial:
      For each gas V in TRAINING_POOL:
        val  = graphs for V
        train = graphs for all other pool gases
        Compute inner val MSE
      Return mean val MSE  (TEST_GAS is NEVER used here)
    """
    def objective(trial: optuna.Trial) -> float:
        hp = {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
            'l2_lambda':     trial.suggest_float('l2_lambda',     1e-4, 1e-2, log=True),
            'hidden_dim':    trial.suggest_categorical('hidden_dim',    [32, 64, 128, 256, 512]),
            'num_mp_layers': trial.suggest_categorical('num_mp_layers', [2, 3, 4, 5, 6, 7]),
            'fusion_dim':    trial.suggest_categorical('fusion_dim',    [16, 32, 64, 128, 256, 512]),
            'dropout':       trial.suggest_float('dropout',       0.01, 0.5),
            'pooling':       trial.suggest_categorical('pooling', ['mean', 'attention', 'sum']),
            'batch_size':    trial.suggest_categorical('batch_size', [8, 16, 32, 64, 128]),
        }

        rotation_mses = []

        for step, val_gas in enumerate(TRAINING_POOL):
            val_raw   = graphs_by_gas.get(val_gas, [])
            train_raw = []
            for g_name in TRAINING_POOL:
                if g_name != val_gas:
                    train_raw.extend(graphs_by_gas.get(g_name, []))

            if not val_raw or not train_raw:
                continue

            try:
                fold_mse = run_training_fold(
                    train_raw, val_raw, feature_dim, hp,
                    max_epochs=HPO_EPOCHS, patience=HPO_PATIENCE)
                rotation_mses.append(fold_mse)
            except Exception as e:
                raise optuna.TrialPruned(f"Fold {val_gas} failed: {e}")

            trial.report(float(np.mean(rotation_mses)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned(
                    f"Pruned after {val_gas} "
                    f"(mean MSE={np.mean(rotation_mses):.4f})")

        return float(np.mean(rotation_mses))

    return objective


def final_evaluation(pool_graphs, test_graphs, feature_dim, hp, experiment_name):
    """Train on full pool, evaluate on locked-away TEST_GAS. Save CSV."""
    train_y, test_y, y_sc = scale_targets(pool_graphs, test_graphs)
    train_sc, test_sc, _, _, _ = standardize_features(train_y, test_y)

    train_loader = DataLoader(train_sc, batch_size=hp['batch_size'],
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=PIN_MEMORY)
    test_loader  = DataLoader(test_sc,  batch_size=hp['batch_size'],
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=PIN_MEMORY)

    model = GasConditionedMPNN(
        node_features=7, edge_features=7, gas_features=feature_dim,
        hidden_dim=hp['hidden_dim'], num_mp_layers=hp['num_mp_layers'],
        fusion_dim=hp['fusion_dim'], l2_lambda=hp['l2_lambda'],
        dropout=hp['dropout'], pooling=hp['pooling'],
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=hp['learning_rate'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS)

    best_tr_loss = float('inf')
    best_state   = None
    no_improve   = 0

    print(f"    Training on pool ({len(pool_graphs)} samples) "
          f"-> evaluating on {TEST_GAS} ({len(test_graphs)} samples)...")

    for epoch in range(FINAL_EPOCHS):
        tr_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler)
        if tr_loss < best_tr_loss:
            best_tr_loss = tr_loss
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve  += 1
        if (epoch + 1) % 100 == 0:
            print(f"      Epoch {epoch+1}  train_loss={tr_loss:.4f}")
        if no_improve >= FINAL_PATIENCE:
            print(f"      Early stop at epoch {epoch+1}")
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Predictions in original log10-Barrer scale
    tp, tt = evaluate(model, test_loader)
    y_pred = y_sc.inverse_transform(tp.reshape(-1, 1)).flatten()
    y_true = y_sc.inverse_transform(tt.reshape(-1, 1)).flatten()

    trp, trt = evaluate(model, train_loader)
    y_pred_tr = y_sc.inverse_transform(trp.reshape(-1, 1)).flatten()
    y_true_tr = y_sc.inverse_transform(trt.reshape(-1, 1)).flatten()

    def metrics(yt, yp):
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        return {
            'r2':   float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0,
            'rmse': float(np.sqrt(np.mean((yp - yt) ** 2))),
            'mae':  float(np.mean(np.abs(yp - yt))),
        }

    test_met  = metrics(y_true, y_pred)
    train_met = metrics(y_true_tr, y_pred_tr)

    print(f"    Test  {TEST_GAS}: R2={test_met['r2']:.4f}  "
          f"RMSE={test_met['rmse']:.4f}  MAE={test_met['mae']:.4f}")
    print(f"    Train pool:   R2={train_met['r2']:.4f}  "
          f"RMSE={train_met['rmse']:.4f}")

    # Save CSVs
    csv_test = f"{experiment_name}_test_{TEST_GAS}_predictions.csv"
    pd.DataFrame({
        'y_true': y_true, 'y_pred': y_pred,
        'residual': y_pred - y_true,
        'gas': TEST_GAS, 'split': 'test', 'experiment': experiment_name,
    }).to_csv(csv_test, index=False)
    print(f"    Saved: {csv_test}")

    csv_train = f"{experiment_name}_train_pool_predictions.csv"
    pd.DataFrame({
        'y_true': y_true_tr, 'y_pred': y_pred_tr,
        'residual': y_pred_tr - y_true_tr,
        'split': 'train', 'experiment': experiment_name,
    }).to_csv(csv_train, index=False)
    print(f"    Saved: {csv_train}")

    return y_true, y_pred, test_met, train_met


# ---------------------------------------------------------------------------
# Descriptor sets: the six from the manuscript plus the revision ablations
# ---------------------------------------------------------------------------
EXPERIMENT_CONFIGS = {
    'Thermodynamic':      {'feature_func': get_gas_features_thermodynamic,      'feature_dim': 5, 'description': 'sigma, epsilon, omega, Tc, Pc'},
    'Kinetic':            {'feature_func': get_gas_features_kinetic,            'feature_dim': 2, 'description': 'd, Vd'},
    'Electrostatics':     {'feature_func': get_gas_features_electrostatics,     'feature_dim': 2, 'description': '|q|, alpha'},
    'Thermo_and_Kinetic': {'feature_func': get_gas_features_thermo_and_kinetic, 'feature_dim': 7, 'description': 'sigma, epsilon, omega, Tc, Pc, d, Vd'},
    'Full':               {'feature_func': get_gas_features_full,               'feature_dim': 9, 'description': 'sigma, epsilon, omega, Tc, Pc, d, Vd, |q|, alpha'},
    'OneHot':             {'feature_func': get_gas_features_onehot,             'feature_dim': 6, 'description': 'Categorical (1-of-6)'},
    'PolymerOnly':        {'feature_func': get_gas_features_none,               'feature_dim': 1, 'description': 'no gas information (constant input)'},
    'Kinetic_d':          {'feature_func': get_gas_features_d_only,             'feature_dim': 1, 'description': 'd only'},
    'Kinetic_Vd':         {'feature_func': get_gas_features_vd_only,            'feature_dim': 1, 'description': 'Vd only'},
    'Kinetic_d_Pc':       {'feature_func': get_gas_features_d_pc,               'feature_dim': 2, 'description': 'd, Pc'},
}

# Single-descriptor ablation of the thermodynamic and electrostatic sets,
# e.g. 'Thermodynamic_Pc' or 'Electrostatics_alpha'
for _set, _keys in {'Thermodynamic': ['sigma', 'epsilon', 'omega', 'Tc', 'Pc'],
                    'Electrostatics': ['q', 'alpha']}.items():
    for _key in _keys:
        EXPERIMENT_CONFIGS[f'{_set}_{_key}'] = {
            'feature_func': single_descriptor(_key), 'feature_dim': 1,
            'description': f'{_key} only'}
