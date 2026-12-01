"""Gas descriptors and the gas-feature vectors of each descriptor set."""
import numpy as np
import pytest

from _loader import literal_constant
from conftest import GASES

# Every script that trains a model on the descriptor table
SCRIPTS = [
    'hyper_opt/gnn_logo_optuna.py',
    'hyper_opt/all_six_gases/gnn_logo_optuna.py',
    'active_learning/ensemble_and_random/CO2/gnn_active.py',
    'active_learning/ensemble_and_random/CO2/ensemble.py',
    'active_learning/evidential/CO2/gnn_active.py',
    'active_learning/evidential/CO2/gnn_evidential_calibrated.py',
    'revision_runs/gcmpnn_core.py',
]


@pytest.mark.parametrize('script', SCRIPTS)
def test_n2_critical_pressure(script):
    # 33.98 bar. The first version of the code used 63.14, the triple-point temperature of N2 in K.
    assert literal_constant(script, 'GAS_PROPERTIES')['N2']['Pc'] == pytest.approx(33.98)


# The thermodynamic and kinetic descriptors, which every script defines. The active-learning scripts
# use only the Kinetic set and keep the older electrostatic keys (q_pos, q_neg), so |q| and alpha
# are compared only where they are defined.
SHARED_KEYS = ['sigma', 'epsilon', 'omega', 'Tc', 'Pc', 'd', 'Vd']


@pytest.mark.parametrize('script', SCRIPTS[1:])
def test_descriptor_table_is_the_same_in_every_script(script):
    ref = literal_constant(SCRIPTS[0], 'GAS_PROPERTIES')
    table = literal_constant(script, 'GAS_PROPERTIES')
    for gas in GASES:
        keys = SHARED_KEYS + [k for k in ('q', 'alpha') if k in table[gas]]
        assert {k: table[gas][k] for k in keys} == {k: ref[gas][k] for k in keys}, gas


def test_final_test_uses_the_same_kinetic_descriptors():
    ref = literal_constant(SCRIPTS[0], 'GAS_PROPERTIES')
    table = literal_constant('final_test/final_test_evaluation.py', 'GAS_PROPERTIES')
    for gas in GASES:
        assert table[gas]['d'] == pytest.approx(ref[gas]['d'])
        assert table[gas]['Vd'] == pytest.approx(ref[gas]['Vd'])


def test_hydrocarbons_lie_beyond_the_training_gases_in_kinetic_diameter():
    # Section 3.3: the five hydrocarbons (3.90-4.50 A) are larger than every training gas (CH4, 3.80 A),
    # and C3H8 and n-C4H10 share the same d, so the hydrocarbon test is an extrapolation in d.
    table = literal_constant('final_test/final_test_evaluation.py', 'GAS_PROPERTIES')
    hydrocarbons = ['C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10']
    assert min(table[h]['d'] for h in hydrocarbons) > max(table[g]['d'] for g in GASES)
    assert table['C3H8']['d'] == table['n-C4H10']['d'] == pytest.approx(4.30)


def test_feature_vectors_have_the_declared_length(logo):
    for name, cfg in logo['EXPERIMENT_CONFIGS'].items():
        for gas in GASES:
            v = cfg['feature_func'](gas)
            assert v.shape == (cfg['feature_dim'],), (name, gas)
            assert v.dtype == np.float32 and np.isfinite(v).all(), (name, gas)


def test_kinetic_set_is_kinetic_diameter_and_diffusion_volume(logo):
    np.testing.assert_allclose(logo['get_gas_features_kinetic']('CO2'), [3.3, 26.9])
    np.testing.assert_allclose(logo['get_gas_features_kinetic']('He'), [2.6, 2.67])


def test_one_hot_encoding(logo):
    onehot = logo['get_gas_features_onehot']
    np.testing.assert_array_equal(np.stack([onehot(g) for g in GASES]), np.eye(6))
    # A gas outside the six base gases gets the zero vector
    assert not onehot('C2H4').any()
