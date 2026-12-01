"""The nested leave-one-gas-out protocol: the held-out gas never enters the hyperparameter search.

The training step is replaced by a stub that records which gases it receives, so nothing is trained.
"""
import numpy as np
import optuna
import pytest

from conftest import GASES

PARAMS = {'learning_rate': 1e-3, 'l2_lambda': 1e-3, 'hidden_dim': 64, 'num_mp_layers': 3,
          'fusion_dim': 64, 'dropout': 0.1, 'pooling': 'mean', 'batch_size': 32}


def test_training_pool_excludes_the_test_gas(logo):
    assert logo['TEST_GAS'] not in logo['TRAINING_POOL']
    assert sorted(logo['TRAINING_POOL'] + [logo['TEST_GAS']]) == sorted(logo['ALL_GASES'])


@pytest.mark.parametrize('test_gas', GASES)
def test_inner_search_rotates_over_the_training_gases_only(logo, monkeypatch, test_gas):
    pool = [g for g in logo['ALL_GASES'] if g != test_gas]
    monkeypatch.setitem(logo, 'TRAINING_POOL', pool)
    calls = []

    def fake_fold(train_raw, val_raw, feature_dim, hp, max_epochs, patience):
        calls.append((set(train_raw), set(val_raw)))
        return float(len(calls))

    monkeypatch.setitem(logo, 'run_training_fold', fake_fold)
    # Stand-in "graphs" are labelled by gas. The held-out gas is present on purpose,
    # to show that the objective ignores it.
    graphs_by_gas = {g: [g] * 3 for g in logo['ALL_GASES']}
    value = logo['make_hpo_objective'](graphs_by_gas, 2)(optuna.trial.FixedTrial(PARAMS))

    assert [val for _, val in calls] == [{g} for g in pool]   # each training gas is validated once
    for train, val in calls:
        assert train == set(pool) - val
        assert test_gas not in train | val
    assert value == pytest.approx(np.mean(range(1, len(pool) + 1)))   # mean inner validation MSE
