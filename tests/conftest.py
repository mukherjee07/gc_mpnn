"""Shared fixtures. Every test runs on the CPU, and none of them trains a model."""
import importlib.util
import sys

import pandas as pd
import pytest
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Batch

from _loader import REPO, load_definitions

RDLogger.DisableLog('rdApp.*')   # the dataset contains SMILES that RDKit cannot parse, by design

GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
LOGO_SCRIPT = 'hyper_opt/gnn_logo_optuna.py'

# Four small p-SMILES: polystyrene, polypropylene, PVC and polyacrylonitrile
POLYMERS = ['[*]CC([*])c1ccccc1', '[*]CC([*])C', '[*]CC([*])Cl', '[*]CC([*])C#N']


@pytest.fixture(scope='session')
def logo():
    """The definitions of hyper_opt/gnn_logo_optuna.py, the leave-one-gas-out training script,
    taken from the file without running its search."""
    return load_definitions(LOGO_SCRIPT, constants=(
        'ALL_GASES', 'GAS_PROPERTIES', 'EXPERIMENT_CONFIGS', 'TEST_GAS', 'TRAINING_POOL',
        'HPO_EPOCHS', 'HPO_PATIENCE'))


@pytest.fixture(scope='session')
def dataset():
    return pd.read_csv(REPO / 'data' / 'Gas_permeability_solubility_diffusivity_wide.csv')


@pytest.fixture(scope='session')
def final_test():
    """final_test/final_test_evaluation.py as a module (its main() is not called), on the CPU."""
    path = REPO / 'final_test' / 'final_test_evaluation.py'
    spec = importlib.util.spec_from_file_location('final_test_evaluation', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # torch_geometric looks up the module of each MessagePassing class
    spec.loader.exec_module(module)
    module.device = torch.device('cpu')
    return module


@pytest.fixture(scope='session')
def pretrained(final_test):
    """The pretrained six-gas model shipped in final_test/, with its scalers."""
    ckpt = torch.load(REPO / 'final_test' / 'gc_mpnn_pretrained_checkpoint.pt',
                      map_location='cpu', weights_only=False)
    model = final_test.GasConditionedMPNN(**ckpt['model_config'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt


def make_batch(ns, gas='CO2', experiment='Kinetic', polymers=POLYMERS, y=None):
    """A batch of the given polymers, all with one gas, built with the script's own functions."""
    feat = ns['EXPERIMENT_CONFIGS'][experiment]['feature_func'](gas)
    y = y if y is not None else [0.1 * i for i in range(len(polymers))]
    records = [{'smiles': s, 'gas': gas, 'permeability': v, 'gas_features': feat}
               for s, v in zip(polymers, y)]
    return Batch.from_data_list(ns['build_pyg_dataset'](records))


def n_atoms_bonds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumAtoms(), mol.GetNumBonds()
