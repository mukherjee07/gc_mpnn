"""Load the function, class and constant definitions of a training script without running it.

The training scripts in hyper_opt/ and active_learning/ run their whole search at import time,
so the tests take only their imports, definitions and the named constants, and execute those.
"""
import ast
import sys
import types
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def load_definitions(relpath, constants=(), extra=None):
    path = REPO / relpath
    tree = ast.parse(path.read_text(), filename=str(path))
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(
                isinstance(t, ast.Name) and t.id in constants for t in node.targets):
            keep.append(node)
    # A registered module, because torch_geometric looks up the module of each MessagePassing class
    name = 'defs_' + '_'.join(Path(relpath).with_suffix('').parts)
    module = types.ModuleType(name)
    sys.modules[name] = module
    ns = module.__dict__
    ns.update({'device': torch.device('cpu'), 'NUM_WORKERS': 0, 'PIN_MEMORY': False, **(extra or {})})
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def literal_constant(relpath, name):
    """The value of a module-level constant written as a literal (for example GAS_PROPERTIES)."""
    tree = ast.parse((REPO / relpath).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'{name} not found in {relpath}')
