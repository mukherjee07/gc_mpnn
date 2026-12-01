"""End-to-end reproduction with the shipped pretrained model (inference only): its recorded training fit
on all six gases, and every hydrocarbon prediction saved in final_test/."""
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.loader import DataLoader

from _loader import REPO
from conftest import GASES


def predict_many(final_test, model, ckpt, pairs, batch_size=256):
    """log10 Barrer predictions for a list of (p-SMILES, gas) pairs, batched, with the saved scalers."""
    cache, graphs = {}, []
    for smiles, gas in pairs:
        if smiles not in cache:
            cache[smiles] = final_test.smiles_to_graph(smiles)
        g = cache[smiles].clone()
        g.gas_features = torch.tensor(final_test.get_gas_features(gas)).unsqueeze(0)
        g.y = torch.zeros(1)
        graphs.append(g)
    scaled = final_test.apply_scalers(graphs, ckpt['node_scaler'], ckpt['edge_scaler'], ckpt['gas_scaler'])
    out = []
    with torch.no_grad():
        for batch in DataLoader(scaled, batch_size=batch_size):
            out.extend(model(batch).numpy().tolist())
    return ckpt['target_scaler'].inverse_transform(np.array(out).reshape(-1, 1)).ravel()


def test_checkpoint_reproduces_its_recorded_training_fit(final_test, pretrained, dataset):
    """The six-gas model scores R2 = 0.998 on its 3,454 training values (log10 Barrer), the value that
    hyper_opt/all_six_gases/ stored in the checkpoint when it trained the model."""
    model, ckpt = pretrained
    pairs, y = [], []
    for i, smiles in enumerate(dataset.smiles_string):
        for gas in GASES:
            v = dataset[f'p_exp_{gas}'].iloc[i]
            if not np.isnan(v) and final_test.smiles_to_graph(smiles) is not None:
                pairs.append((smiles, gas))
                y.append(v + 10.0)   # dataset units are log10(Barrer) - 10
    y = np.array(y)
    pred = predict_many(final_test, model, ckpt, pairs)
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert len(y) == 3454
    assert ckpt['trained_on_gases'] == GASES
    assert r2 == pytest.approx(ckpt['train_r2'], abs=1e-6)
    assert rmse == pytest.approx(ckpt['train_rmse'], abs=1e-6)


def test_every_saved_hydrocarbon_prediction_is_reproduced(final_test, pretrained):
    """All repeat units and gases in final_test/inference_predictions_all.csv, including the five
    hydrocarbons that the model never saw, are reproduced from the checkpoint."""
    model, ckpt = pretrained
    saved = pd.read_csv(REPO / 'final_test' / 'inference_predictions_all.csv')
    units = pd.concat([
        saved[['smiles_1', 'gas', 'y_pred_1_log10']].set_axis(['smiles', 'gas', 'pred'], axis=1),
        saved[['smiles_2', 'gas', 'y_pred_2_log10']].set_axis(['smiles', 'gas', 'pred'], axis=1),
    ]).dropna().drop_duplicates(['smiles', 'gas'])
    assert set(units.gas) >= {'C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10'}
    pred = predict_many(final_test, model, ckpt, list(zip(units.smiles, units.gas)))
    np.testing.assert_allclose(pred, units.pred, atol=1e-3)   # saved to 4 decimals
