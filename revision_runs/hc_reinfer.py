#!/usr/bin/env python
# coding: utf-8
"""
Comment 3.6: correct the SMILES of the hydrocarbon test set and re-run the hydrocarbon
inference of every saved six-gas model (no retraining).

Corrections (row = row of data/new_test_set.csv, 0-based):
  rows 3-5    PPO, poly(2,6-dimethyl-1,4-phenylene oxide): the unit was the 1,2-linked isomer
              [*]Oc1c(C)cc(C)cc1[*]; now [*]Oc1c(C)cc([*])cc1C (the unit in the training set)
  rows 4-5    second unit, poly(2,6-diphenyl-1,4-phenylene oxide): also 1,2-linked; now
              [*]Oc1c(-c2ccccc2)cc([*])cc1-c1ccccc1 (the unit in the training set)
  row 16      poly(trimethylsilyl norbornene): the two 'copolymer' units differed only in
              stereo labels, which the graph does not encode, so it is a homopolymer
  rows 53-56  poly(2-ethyl-2-oxazoline): the carbonyl was in the backbone; now [*]CCN([*])C(=O)CC
  row 53      0% salt: a homopolymer (mf_2 = 0), so the salt column is cleared
  row 58      AgBF4 had been entered as [Ag+].[Br-]; now [Ag+].F[B-](F)(F)F
  row 59      AgClO3 had been entered as [Ag+].[Cl-]; now [Ag+].[O-]Cl(=O)=O

Usage:
  python hc_reinfer.py --results <revision_results> --check     # original SMILES: must reproduce
  python hc_reinfer.py --results <revision_results>             # corrected SMILES -> <results>/hc_corrected
"""
import argparse
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_test_evaluation as fte  # noqa: E402
import gcmpnn_core as core  # noqa: E402

ORIGINAL_CSV = os.path.join(HERE, 'data', 'new_test_set.csv')
CORRECTED_CSV = os.path.join(HERE, 'data', 'new_test_set_corrected.csv')
PPO = '[*]Oc1c(C)cc([*])cc1C'
PPO_WRONG = '[*]Oc1c(C)cc(C)cc1[*]'
DPPO = '[*]Oc1c(-c2ccccc2)cc([*])cc1-c1ccccc1'
DPPO_WRONG = '[*]Oc1c(c(cc(c1)c2ccccc2)c3ccccc3)[*]'
PEOX = '[*]CCN([*])C(=O)CC'
PEOX_WRONG = '[*]N(CC)CC(C([*])=O)'
HYDROCARBON_PC = {'C2H4': 50.41, 'C2H6': 48.72, 'C3H6': 45.55, 'C3H8': 42.51, 'n-C4H10': 37.96}
SEEDS = [42, 1, 2, 3, 4]
TAGS = {'d + Vd': 'Kinetic', 'd only': 'Kinetic_d', 'Vd only': 'Kinetic_Vd', 'd + Pc': 'Kinetic_d_Pc'}


def corrected_table():
    d = pd.read_csv(ORIGINAL_CSV)
    s1, s2 = 'smiles_string_1', 'smiles_string_2'

    def fix(rows, col, old, new):
        for r in rows:
            assert d.at[r, col] == old, (r, col, d.at[r, col])
            d.at[r, col] = new

    fix([3, 4, 5], s1, PPO_WRONG, PPO)
    fix([4, 5], s2, DPPO_WRONG, DPPO)
    fix([53, 54, 55, 56], s1, PEOX_WRONG, PEOX)
    fix([58], s2, '[Ag+].[Br-]', '[Ag+].F[B-](F)(F)F')
    fix([59], s2, '[Ag+].[Cl-]', '[Ag+].[O-]Cl(=O)=O')
    assert 'norborene' in d.at[16, 'Polymer'] and d.at[16, s1].replace('@', '') == d.at[16, s2].replace('@', '')
    assert d.at[53, 'mf_2'] == 0.0
    for r in (16, 53):
        d.at[r, s2] = np.nan
        d.at[r, 'mf_1'] = np.nan
        d.at[r, 'mf_2'] = np.nan
    return d


def runs(R):
    C = os.path.join(R, 'combined_20261125')
    out = {}
    for inp, tag in TAGS.items():
        for s in SEEDS:
            out[(inp, s)] = os.path.join(C, f'seeds_allsix_{tag}_s{s}', 'gc_mpnn_checkpoint.pt')
    # The original six-gas Kinetic run (seed 42), kept with the paper's figures
    out[('d + Vd', 42)] = os.path.join(os.path.dirname(os.path.abspath(R)), 'Figures', 'SI_figures',
                                       'six_hcs', 'final_model', 'gc_mpnn_pretrained_checkpoint.pt')
    out[('d + Pc', 42)] = os.path.join(R, 'd_pc_3608809', 'retune_Kinetic_d_Pc_all6',
                                       'gc_mpnn_checkpoint.pt')
    return {k: os.path.normpath(v) for k, v in out.items()}


def reference_predictions(R, inp, s):
    C = os.path.join(R, 'combined_20261125')
    if (inp, s) == ('d + Vd', 42):
        return os.path.join(HERE, 'reference', 'original_allsix_inference_predictions_all.csv')
    if (inp, s) == ('d + Pc', 42):
        return os.path.join(R, 'd_pc_3608809', 'retune_Kinetic_d_Pc_all6', 'inference_predictions_all.csv')
    return os.path.join(C, f'seeds_allsix_{TAGS[inp]}_s{s}', 'inference_predictions_all.csv')


def infer(ckpt, inp, test_csv, out_csv):
    default = fte.get_gas_features
    if inp in ('d only', 'Vd only'):
        key = 'd' if inp == 'd only' else 'Vd'
        fte.get_gas_features = lambda gas: np.array([fte.GAS_PROPERTIES[gas][key]], dtype=np.float32)
    elif inp == 'd + Pc':
        pc = {**{g: core.GAS_PROPERTIES[g]['Pc'] for g in core.ALL_GASES}, **HYDROCARBON_PC}
        fte.get_gas_features = lambda gas: np.array([fte.GAS_PROPERTIES[gas]['d'], pc[gas]],
                                                    dtype=np.float32)
    fte.CHECKPOINT_PATH, fte.TEST_CSV, fte.OUTPUT_CSV = ckpt, test_csv, out_csv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fte.main()
    finally:
        fte.get_gas_features = default


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--check', action='store_true',
                   help='re-run with the original SMILES and compare with the saved predictions')
    a = p.parse_args()
    R = a.results
    if a.check:
        test_csv, out_root = ORIGINAL_CSV, os.path.join(R, 'hc_reinfer_check')
    else:
        corrected_table().to_csv(CORRECTED_CSV, index=False)
        test_csv, out_root = CORRECTED_CSV, os.path.join(R, 'hc_corrected')
        print(f'Wrote {CORRECTED_CSV}')
    for (inp, s), ckpt in runs(R).items():
        assert os.path.exists(ckpt), ckpt
        name = f"allsix_{TAGS[inp]}_s{s}"
        os.makedirs(os.path.join(out_root, name), exist_ok=True)
        out_csv = os.path.join(out_root, name, 'inference_predictions_all.csv')
        infer(ckpt, inp, test_csv, out_csv)
        new = pd.read_csv(out_csv)
        if a.check:
            ref = pd.read_csv(reference_predictions(R, inp, s))
            diff = np.nanmax(np.abs(new.y_pred_log10.to_numpy() - ref.y_pred_log10.to_numpy()))
            print(f'{inp:8s} seed {s:2d}: max |new - saved| = {diff:.4f}')
        else:
            print(f'{inp:8s} seed {s:2d}: {out_csv}')


if __name__ == '__main__':
    main()
