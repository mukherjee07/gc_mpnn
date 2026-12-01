"""The scripts share their featurization and model code with hyper_opt/gnn_logo_optuna.py.

Each script is a self-contained copy, so these tests check that the copies have not drifted apart
(docstrings and type annotations are ignored).
"""
import ast

import pytest

from _loader import REPO
from conftest import LOGO_SCRIPT

GRAPH = ['smiles_to_graph', 'MPNNLayer']
MODEL = GRAPH + ['GasConditionedMPNN', 'train_epoch', 'evaluate']
FEATURES = ['get_gas_features_thermodynamic', 'get_gas_features_kinetic', 'get_gas_features_electrostatics',
            'get_gas_features_thermo_and_kinetic', 'get_gas_features_full', 'get_gas_features_onehot']

SHARED = {
    'hyper_opt/all_six_gases/gnn_logo_optuna.py': MODEL + FEATURES + ['build_pyg_dataset'],
    'active_learning/ensemble_and_random/CO2/gnn_active.py': MODEL,
    'active_learning/ensemble_and_random/CO2/ensemble.py': MODEL,
    'active_learning/evidential/CO2/gnn_active.py': MODEL,
    'active_learning/evidential/CO2/gnn_evidential_calibrated.py': GRAPH,   # its own evidential head
    'final_test/final_test_evaluation.py': GRAPH,   # model checked in test_pretrained.py
    'revision_runs/gcmpnn_core.py': MODEL + FEATURES + [
        'set_seeds', 'create_dataset', 'build_pyg_dataset', 'standardize_features', 'scale_targets',
        'run_training_fold', 'make_hpo_objective', 'final_evaluation'],
}


class _Normalize(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.returns, node.decorator_list = None, []
        for a in node.args.args + node.args.kwonlyargs:
            a.annotation = None
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        return node


def definitions(relpath):
    tree = _Normalize().visit(ast.parse((REPO / relpath).read_text()))
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.parametrize('script', sorted(SHARED))
def test_shared_code_is_identical(script):
    ref, defs = definitions(LOGO_SCRIPT), definitions(script)
    for name in SHARED[script]:
        assert name in defs, f'{name} missing from {script}'
        assert defs[name] == ref[name], f'{name} in {script} differs from {LOGO_SCRIPT}'
