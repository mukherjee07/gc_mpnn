"""Feature and target scaling: the scalers are fitted on the training graphs only."""
import numpy as np

from conftest import POLYMERS, make_batch


def _graphs(logo, gas, polymers, y):
    return make_batch(logo, gas=gas, polymers=polymers, y=y).to_data_list()


def test_feature_scalers_are_fitted_on_training_graphs(logo):
    train = (_graphs(logo, 'He', POLYMERS[:2], [1.0, 2.0])
             + _graphs(logo, 'N2', POLYMERS[2:], [0.5, -0.5]))
    val = _graphs(logo, 'CO2', POLYMERS[:1], [3.0])
    train_sc, val_sc, node_sc, _, gas_sc = logo['standardize_features'](train, val)

    np.testing.assert_allclose(node_sc.mean_, np.vstack([g.x.numpy() for g in train]).mean(0), rtol=1e-6)
    # The held-out gas does not enter the gas scaler, and is transformed with the training statistics
    np.testing.assert_allclose(gas_sc.mean_, np.mean([[2.6, 2.67], [3.64, 18.5]], axis=0), rtol=1e-6)
    expected = (np.array([3.3, 26.9]) - gas_sc.mean_) / gas_sc.scale_
    np.testing.assert_allclose(val_sc[0].gas_features.numpy().ravel(), expected, rtol=1e-5)
    # The input graphs are not modified
    np.testing.assert_allclose(val[0].gas_features.numpy().ravel(), [3.3, 26.9])


def test_target_scaler_is_fitted_on_training_targets(logo):
    train = _graphs(logo, 'He', POLYMERS[:3], [1.0, 2.0, 3.0])
    val = _graphs(logo, 'CO2', POLYMERS[3:], [5.0])
    train_y, val_y, y_sc = logo['scale_targets'](train, val)

    assert y_sc.mean_[0] == 2.0
    np.testing.assert_allclose([g.y.item() for g in train_y], (np.array([1, 2, 3]) - 2.0) / np.std([1, 2, 3]),
                               rtol=1e-6)
    np.testing.assert_allclose(val_y[0].y.item(), (5.0 - 2.0) / np.std([1, 2, 3]), rtol=1e-6)
    np.testing.assert_allclose(y_sc.inverse_transform([[val_y[0].y.item()]]), [[5.0]], rtol=1e-6)
