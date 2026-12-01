"""Smoke tests of the pretrained six-gas model in final_test/ (inference only)."""
import numpy as np
import pandas as pd
import pytest
import torch

from _loader import REPO
from conftest import make_batch

SAVED = REPO / 'final_test' / 'inference_predictions_all.csv'


@pytest.fixture(scope='module')
def saved():
    return pd.read_csv(SAVED)


def test_pretrained_model_reproduces_the_saved_predictions(final_test, pretrained, saved):
    model, ckpt = pretrained
    scalers = [ckpt[k] for k in ('node_scaler', 'edge_scaler', 'gas_scaler', 'target_scaler')]
    homo = saved[saved.is_copolymer == 'No']
    rows = homo[homo.smiles_1.isin(homo.smiles_1.drop_duplicates().head(4))]   # 4 polymers x 11 gases
    assert len(rows) == 44
    for _, r in rows.iterrows():
        pred = final_test.predict_smiles(r.smiles_1, r.gas, model, *scalers)
        assert pred == pytest.approx(r.y_pred_1_log10, abs=1e-3), (r.polymer_name, r.gas)


def test_two_component_predictions_follow_eq19(saved):
    # log10 P = phi1 log10 P1 + phi2 log10 P2, from the model predictions for the two repeat units
    co = saved[saved.is_copolymer == 'Yes'].dropna(subset=['y_pred_1_log10', 'y_pred_2_log10'])
    assert len(co) > 0
    np.testing.assert_allclose(co.y_pred_log10, co.mf_1 * co.y_pred_1_log10 + co.mf_2 * co.y_pred_2_log10,
                               atol=2e-4)


def test_inference_model_matches_the_training_model(logo, pretrained):
    """The model class in final_test/ gives the same output as the one used for training."""
    model, ckpt = pretrained
    train_model = logo['GasConditionedMPNN'](**ckpt['model_config'])
    train_model.load_state_dict(model.state_dict())
    train_model.eval()
    batch = make_batch(logo)
    with torch.no_grad():
        assert torch.allclose(model(batch), train_model(batch))
