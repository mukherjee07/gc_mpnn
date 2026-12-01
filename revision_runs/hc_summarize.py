#!/usr/bin/env python
# coding: utf-8
"""
Hydrocarbon results after the SMILES corrections of Comment 3.6 (hc_reinfer.py), for the
tables and text of the revision.

Groups of the 63 hydrocarbon-test entries (corrected set):
  complex      polymer-silver salt complexes (second component contains Ag); facilitated
               transport, outside the scope of a model of neat polymers. They contribute only
               C3H6 and C3H8 samples and are excluded from the headline values.
  copolymer    two polymer units (the two PPO copolymers)
  homopolymer  every other entry
Headline = homopolymers + copolymers.

Polymer overlap (Comment 3.5) is matched at the polymer level: stereo labels are removed and
the repeat unit is closed into a ring through its two attachment points, so that SMILES that
start the repeat unit at different atoms give the same key.

Outputs in <results>/summary_hc_corrected/:
  hc_metrics.csv     five-run mean and SD of each metric, per gas input, hydrocarbon and subset
  hc_bootstrap.csv   Kinetic model: bootstrap 95% CIs (2,000 resamples, metric averaged over runs)
  hc_groups.csv      Kinetic model: homopolymers, copolymers and complexes over all hydrocarbons
  hc_overlap.csv     Kinetic model: shared / unseen homopolymers and copolymers per hydrocarbon
  logo_overlap.txt   LOGO: test polymers of each held-out gas without a training-gas measurement

Usage:  python hc_summarize.py --results <revision_results> --mapping <SI_dataset_mapping.csv>
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_task import score  # noqa: E402

HC = ['C2H4', 'C2H6', 'C3H6', 'C3H8', 'n-C4H10']
GASES = ['He', 'H2', 'N2', 'O2', 'CH4', 'CO2']
TAGS = {'d + Vd': 'Kinetic', 'd only': 'Kinetic_d', 'Vd only': 'Kinetic_Vd', 'd + Pc': 'Kinetic_d_Pc'}
SEEDS = [42, 1, 2, 3, 4]
METRICS = ['r2', 'pearson_r', 'spearman_rho', 'mae', 'bias', 'calib_slope']
B = 2000


def polykey(smi):
    """Polymer-level key of a repeat unit: no stereo, ends joined into a ring."""
    if not isinstance(smi, str) or not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    dummies = [a for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    plain = Chem.MolToSmiles(m, isomericSmiles=False)
    if len(dummies) != 2:
        return plain
    (d1, d2) = dummies
    n1, n2 = d1.GetNeighbors(), d2.GetNeighbors()
    if len(n1) != 1 or len(n2) != 1 or n1[0].GetIdx() == n2[0].GetIdx():
        return plain
    a, b = n1[0].GetIdx(), n2[0].GetIdx()
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
        bt = m.GetBondBetweenAtoms(d1.GetIdx(), a).GetBondType()
        rw = Chem.RWMol(m)
        if rw.GetBondBetweenAtoms(a, b) is None:
            rw.AddBond(a, b, bt)
        for idx in sorted([d1.GetIdx(), d2.GetIdx()], reverse=True):
            rw.RemoveAtom(idx)
        ring = rw.GetMol()
        Chem.SanitizeMol(ring)
        return 'ring:' + Chem.MolToSmiles(ring, isomericSmiles=False)
    except Exception:
        return plain


def group(row):
    s2 = row.smiles_2 if isinstance(row.smiles_2, str) else ''
    if 'Ag' in s2:
        return 'complex'
    return 'copolymer' if s2 else 'homopolymer'


def load_runs(R):
    out = {}
    for inp, tag in TAGS.items():
        for s in SEEDS:
            d = pd.read_csv(os.path.join(R, 'hc_corrected', f'allsix_{tag}_s{s}', 'inference_predictions_all.csv'))
            # 11 rows (gases) per test entry, in file order ('polymer_name' holds the polymer class)
            d['entry'] = np.arange(len(d)) // 11
            d = d[(d.is_ood == 'Yes') & d.y_true_log10.notna()].reset_index(drop=True)
            d['group'] = d.apply(group, axis=1)
            out[(inp, s)] = d
    return out


SUBSETS = {'headline': lambda d: d.group != 'complex', 'with_complexes': lambda d: d.group == d.group,
           'complex': lambda d: d.group == 'complex', 'homopolymer': lambda d: d.group == 'homopolymer',
           'copolymer': lambda d: d.group == 'copolymer'}


def metrics_table(runs):
    rows = []
    for inp in TAGS:
        for gas in HC + ['all']:
            for sub, sel in SUBSETS.items():
                per = []
                for s in SEEDS:
                    d = runs[(inp, s)]
                    d = d[sel(d) & ((d.gas == gas) if gas != 'all' else True)]
                    if len(d) < 3:
                        break
                    per.append(score(d.y_true_log10, d.y_pred_log10))
                if len(per) < len(SEEDS):
                    continue
                r = {'gas_input': inp, 'gas': gas, 'subset': sub, 'n': per[0]['n']}
                for k in METRICS:
                    v = np.array([p[k] for p in per])
                    r[k + '_mean'], r[k + '_sd'] = v.mean(), v.std(ddof=1)
                rows.append(r)
    return pd.DataFrame(rows)


def bootstrap(runs, inp='d + Vd', seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for gas in HC:
        ds = [runs[(inp, s)] for s in SEEDS]
        ds = [d[(d.gas == gas) & (d.group != 'complex')].reset_index(drop=True) for d in ds]
        n = len(ds[0])
        assert all((d.entry.to_numpy() == ds[0].entry.to_numpy()).all() for d in ds)
        Y = ds[0].y_true_log10.to_numpy()
        P = np.stack([d.y_pred_log10.to_numpy() for d in ds])
        full = [score(Y, p) for p in P]
        boots = {k: [] for k in METRICS}
        for _ in range(B):
            idx = rng.integers(0, n, n)
            y = Y[idx]
            if np.std(y) == 0:
                continue
            sc = [score(y, p[idx]) for p in P]
            for k in METRICS:
                boots[k].append(np.nanmean([x.get(k, np.nan) for x in sc]))
        r = {'gas': gas, 'n': n}
        for k in METRICS:
            v = np.array([x[k] for x in full])
            r[k + '_mean'], r[k + '_sd'] = v.mean(), v.std(ddof=1)
            r[k + '_lo'], r[k + '_hi'] = np.nanpercentile(boots[k], [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def groups_table(runs, inp='d + Vd'):
    rows = []
    for g in ['homopolymer', 'copolymer', 'complex']:
        mae, bias, n = [], [], None
        for s in SEEDS:
            d = runs[(inp, s)]
            d = d[d.group == g]
            n = len(d)
            res = d.y_pred_log10 - d.y_true_log10
            mae.append(res.abs().mean())
            bias.append(res.mean())
        rows.append({'group': g, 'n_samples': n, 'n_entries': runs[(inp, 42)][runs[(inp, 42)].group == g]
                     .entry.nunique(), 'mae_mean': np.mean(mae), 'mae_sd': np.std(mae, ddof=1),
                     'bias_mean': np.mean(bias)})
    return pd.DataFrame(rows)


def training_keys(mapping):
    m = pd.read_csv(mapping)
    m = m[m.used]
    return {g: set(m[m.gas == g].smiles.map(polykey)) for g in GASES}, set(m.smiles.map(polykey))


def overlap_table(runs, train_all, inp='d + Vd'):
    cache = {}

    def key(s):
        if s not in cache:
            cache[s] = polykey(s)
        return cache[s]

    def status(row):
        if row.group == 'copolymer':
            return 'copolymer'
        return 'shared homopolymer' if key(row.smiles_1) in train_all else 'unseen homopolymer'

    rows = []
    for gas in HC + ['all']:
        for st in ['shared homopolymer', 'unseen homopolymer', 'copolymer']:
            mae, n = [], 0
            for s in SEEDS:
                d = runs[(inp, s)]
                d = d[(d.group != 'complex') & ((d.gas == gas) if gas != 'all' else True)]
                d = d[d.apply(status, axis=1) == st]
                n = len(d)
                if n:
                    mae.append((d.y_pred_log10 - d.y_true_log10).abs().mean())
            rows.append({'gas': gas, 'status': st, 'n': n,
                         'mae_mean': np.mean(mae) if mae else np.nan,
                         'mae_sd': np.std(mae, ddof=1) if len(mae) > 1 else np.nan})
    d = runs[(inp, 42)]
    ents = d.drop_duplicates('entry')
    lines = []
    for _, r in ents.iterrows():
        if r.group == 'copolymer':
            lines.append(f"  copolymer units shared: entry {r.entry} ({r.smiles_1} + {r.smiles_2}): "
                         f"{key(r.smiles_1) in train_all}, {key(r.smiles_2) in train_all}")
    return pd.DataFrame(rows), lines


def logo_overlap(mapping):
    m = pd.read_csv(mapping)
    m = m[m.used].copy()
    m['key'] = m.smiles.map(polykey)
    m['canon'] = m.canonical_smiles
    out = ['LOGO: test polymers of each held-out gas that have no measurement for any of the other',
           'five gases, matched by RDKit-canonical SMILES (as before) and at the polymer level (new).']
    for g in GASES:
        test = m[m.gas == g]
        other = m[m.gas != g]
        unseen_c = (~test.canon.isin(set(other.canon))).sum()
        unseen_k = (~test.key.isin(set(other.key))).sum()
        out.append(f'  {g:4s} n={len(test):4d}  unseen (canonical SMILES) = {unseen_c}   unseen (polymer level) = {unseen_k}')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--mapping', required=True)
    a = p.parse_args()
    out = os.path.join(a.results, 'summary_hc_corrected')
    os.makedirs(out, exist_ok=True)
    runs = load_runs(a.results)
    mt = metrics_table(runs)
    mt.to_csv(os.path.join(out, 'hc_metrics.csv'), index=False)
    bs = bootstrap(runs)
    bs.to_csv(os.path.join(out, 'hc_bootstrap.csv'), index=False)
    gr = groups_table(runs)
    gr.to_csv(os.path.join(out, 'hc_groups.csv'), index=False)
    _, train_all = training_keys(a.mapping)
    ov, colines = overlap_table(runs, train_all)
    ov.to_csv(os.path.join(out, 'hc_overlap.csv'), index=False)
    lo = logo_overlap(a.mapping)
    open(os.path.join(out, 'logo_overlap.txt'), 'w').write('\n'.join(lo + [''] + colines) + '\n')
    pd.set_option('display.width', 250)
    print(mt[mt.subset.isin(['headline', 'with_complexes'])].round(3).to_string())
    print(bs.round(3).to_string())
    print(gr.round(3).to_string())
    print(ov.round(3).to_string())
    print('\n'.join(lo + colines))


if __name__ == '__main__':
    main()
