"""Symmetries the model must respect: a prediction depends only on the polymer and the gas, not on how
the polymer is written down, nor on which other polymers share its batch (inference only)."""
import numpy as np
import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from conftest import GASES

POLYMERS = {
    'polysulfone': '[*]Oc1ccc(C(C)(C)c2ccc(Oc3ccc(S(=O)(=O)c4ccc([*])cc4)cc3)cc2)cc1',
    'PTMSP': '[*]C(C)=C([*])[Si](C)(C)C',
    'ethyl cellulose': '[*]OC[C@H]1O[C@@H](OCC)[C@H](O)[C@@H](OCC)[C@H]1O[*]',
}


def _predict(final_test, model, ckpt, smiles, gas):
    return final_test.predict_smiles(smiles, gas, model, ckpt['node_scaler'], ckpt['edge_scaler'],
                                     ckpt['gas_scaler'], ckpt['target_scaler'])


@pytest.mark.parametrize('name', sorted(POLYMERS))
def test_prediction_does_not_depend_on_atom_order(final_test, pretrained, name):
    """Five randomized SMILES of the same repeat unit (the atoms numbered in a different order) give the
    same permeability for every gas: message passing and pooling are invariant to node permutation."""
    model, ckpt = pretrained
    smiles = POLYMERS[name]
    variants = list(Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(smiles), 5, randomSeed=7))
    assert len(set(variants) | {smiles}) > 1
    for gas in GASES + ['C3H8']:
        ref = _predict(final_test, model, ckpt, smiles, gas)
        for v in variants:
            assert _predict(final_test, model, ckpt, v, gas) == pytest.approx(ref, abs=1e-4), (name, gas, v)


def test_prediction_does_not_depend_on_the_rest_of_the_batch(final_test, pretrained):
    """In evaluation mode, a polymer predicted alone and inside a mixed batch gets the same value."""
    model, ckpt = pretrained
    pairs = [(s, g) for s in POLYMERS.values() for g in ('He', 'CO2', 'C2H4')]
    graphs = []
    for smiles, gas in pairs:
        g = final_test.smiles_to_graph(smiles)
        g.gas_features = torch.tensor(final_test.get_gas_features(gas)).unsqueeze(0)
        g.y = torch.zeros(1)
        graphs.append(g)
    scaled = final_test.apply_scalers(graphs, ckpt['node_scaler'], ckpt['edge_scaler'], ckpt['gas_scaler'])
    with torch.no_grad():
        out = model(Batch.from_data_list(scaled)).numpy()
    batched = ckpt['target_scaler'].inverse_transform(out.reshape(-1, 1)).ravel()
    alone = [_predict(final_test, model, ckpt, s, g) for s, g in pairs]
    np.testing.assert_allclose(batched, alone, atol=1e-5)
