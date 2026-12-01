"""Short training runs with the training script's own functions: a small model fits a subset of the data,
and one inner fold of the hyperparameter search runs end to end.

These tests train a (small) model, so they run on GitHub Actions only. Set GCMPNN_TRAINING_TESTS=1 to
run them elsewhere."""
import os

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

pytestmark = pytest.mark.skipif(
    os.environ.get('CI') != 'true' and os.environ.get('GCMPNN_TRAINING_TESTS') != '1',
    reason='trains a small model; runs on GitHub Actions (set GCMPNN_TRAINING_TESTS=1 to run here)')

SMALL = dict(node_features=7, edge_features=7, gas_features=2, hidden_dim=32, num_mp_layers=2,
             fusion_dim=16, l2_lambda=1e-4, dropout=0.0, pooling='mean')


def _graphs(logo, dataset, monkeypatch, gases, n_polymers):
    rows = dataset[dataset.smiles_string.map(lambda s: logo['smiles_to_graph'](s) is not None)].head(n_polymers)
    monkeypatch.setitem(logo, 'smiles', rows['smiles_string'].reset_index(drop=True))
    monkeypatch.setitem(logo, 'p_exp_map', {g: rows[f'p_exp_{g}'].reset_index(drop=True) for g in logo['ALL_GASES']})
    return logo['build_pyg_dataset'](logo['create_dataset']('Kinetic', gas_subset=gases))


def test_a_small_model_fits_a_subset_of_the_data(logo, dataset, monkeypatch):
    graphs = _graphs(logo, dataset, monkeypatch, ['He', 'N2', 'CO2'], 40)
    train_y, _, _ = logo['scale_targets'](graphs, graphs[:1])
    train, _, _, _, _ = logo['standardize_features'](train_y, train_y[:1])
    logo['set_seeds'](0)
    model = logo['GasConditionedMPNN'](**SMALL)
    loader = DataLoader(train, batch_size=16, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = [logo['train_epoch'](model, loader, torch.nn.MSELoss(), optimizer) for _ in range(40)]
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.5 * losses[0], losses


def test_one_inner_fold_runs_end_to_end(logo, dataset, monkeypatch):
    graphs = _graphs(logo, dataset, monkeypatch, ['He', 'O2'], 30)
    train_raw = [g for g in graphs if g.gas_name == 'He']
    val_raw = [g for g in graphs if g.gas_name == 'O2']
    hp = {'learning_rate': 1e-3, 'l2_lambda': 1e-4, 'hidden_dim': 32, 'num_mp_layers': 2,
          'fusion_dim': 16, 'dropout': 0.1, 'pooling': 'attention', 'batch_size': 16}
    logo['set_seeds'](0)
    val_mse = logo['run_training_fold'](train_raw, val_raw, 2, hp, max_epochs=5, patience=3)
    assert np.isfinite(val_mse) and val_mse > 0
