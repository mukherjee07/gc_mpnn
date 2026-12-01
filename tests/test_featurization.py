"""Polymer graphs built from p-SMILES, and the dataset counts reported in the manuscript."""
import collections

from conftest import GASES, POLYMERS, n_atoms_bonds

POLYSTYRENE = POLYMERS[0]
UNPARSEABLE = 'C1(O[d])=CC=CC=C1O[e]'   # placeholder labels, as in 55 entries of the source data


def test_graph_shapes(logo):
    g = logo['smiles_to_graph'](POLYSTYRENE)
    n_atoms, n_bonds = n_atoms_bonds(POLYSTYRENE)
    assert g.x.shape == (n_atoms, 7)
    assert g.edge_index.shape == (2, 2 * n_bonds)
    assert g.edge_attr.shape == (2 * n_bonds, 7)


def test_every_bond_is_stored_in_both_directions(logo):
    g = logo['smiles_to_graph'](POLYSTYRENE)
    pairs = set(map(tuple, g.edge_index.t().tolist()))
    assert all((j, i) in pairs for i, j in pairs)


def test_node_features(logo):
    g = logo['smiles_to_graph'](POLYSTYRENE)
    assert int((g.x[:, 0] == 0).sum()) == 2   # the two attachment points [*] are atoms with Z = 0
    assert int(g.x[:, 4].sum()) == 6          # six aromatic carbons


def test_unparseable_smiles_gives_no_graph(logo):
    assert logo['smiles_to_graph'](UNPARSEABLE) is None


def test_build_pyg_dataset_skips_unparseable_entries(logo):
    feat = logo['get_gas_features_kinetic']('CO2')
    records = [{'smiles': s, 'gas': 'CO2', 'permeability': 1.5, 'gas_features': feat}
               for s in (POLYSTYRENE, UNPARSEABLE)]
    graphs = logo['build_pyg_dataset'](records)
    assert len(graphs) == 1
    g = graphs[0]
    assert g.gas_features.shape == (1, 2)
    assert g.y.item() == 1.5 and g.gas_name == 'CO2'


def test_dataset_counts_match_the_manuscript(logo, dataset, monkeypatch):
    # Section 2.1 and Table 3: 1,050 source rows, 3,748 experimental permeability values from
    # 770 polymers, of which 3,454 values from 715 polymers have SMILES that RDKit can parse.
    monkeypatch.setitem(logo, 'smiles', dataset['smiles_string'])
    monkeypatch.setitem(logo, 'p_exp_map', {g: dataset[f'p_exp_{g}'] for g in GASES})
    records = logo['create_dataset']('Kinetic')
    parses = {s: logo['smiles_to_graph'](s) is not None for s in {r['smiles'] for r in records}}
    used = [r for r in records if parses[r['smiles']]]

    assert len(dataset) == 1050
    assert (len(records), len(parses)) == (3748, 770)
    assert (len(used), len({r['smiles'] for r in used})) == (3454, 715)
    assert collections.Counter(r['gas'] for r in used) == {
        'He': 408, 'H2': 461, 'N2': 678, 'O2': 695, 'CH4': 568, 'CO2': 644}
