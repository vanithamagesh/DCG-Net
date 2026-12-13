"""Test-set flag files used by evaluate.py and scoring_rules.py.

test_flags.csv:      exclude (test NEOs that also have a NEOWISE PDS diameter) and
                     spitzer_verified (label matches the Trilling et al. 2010/2016 tables).
test_flags_phys.csv: the same plus with_ztf_phys (object has a ZTF phase-curve fit) and
                     window_with_ztf_phys (fit and 70 m <= D <= 280 m), indexed like the test split.
Usage: python make_flags.py --labels ir_labels.csv --names neo_query_names.csv
                            [--phys dataset_phys.pt] --out DIR
"""
import argparse, os
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True, help='parse_labels.py output')
    ap.add_argument('--names', required=True, help='name, q (query key), split for every labelled NEO')
    ap.add_argument('--phys', help='augment_physics.py *_phys.pt dataset, for the phase-curve flags')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    L = pd.read_csv(a.labels, dtype={'qkey': str})
    q = pd.read_csv(a.names, dtype={'q': str})
    nw = set(L[L.source == 'NEOWISE_PDS'].qkey)
    sp = set(L[L.source.str.startswith('Spitzer')].qkey)
    f = pd.DataFrame({'name': q.name, 'exclude': q.q.isin(nw) & (q.split == 'neo_test'),
                      'spitzer_verified': q.q.isin(sp) & ~q.q.isin(nw)})
    f.to_csv(os.path.join(a.out, 'test_flags.csv'), index=False)
    print(f[['exclude', 'spitzer_verified']].sum().to_dict())
    if a.phys:
        import torch
        D = torch.load(a.phys, weights_only=False)
        split = np.array(D['split']); te = np.flatnonzero(split == 'neo_test')
        names = np.array(D['name'])[te]
        fl = f.drop_duplicates('name').set_index('name').reindex(pd.Index(names, name='name'))
        fl[['exclude', 'spitzer_verified']] = fl[['exclude', 'spitzer_verified']].fillna(False).astype(bool)
        d = 10 ** D['logD'].numpy()[te]
        fl['with_ztf_phys'] = D['has_hz'].numpy()[te] > 0
        fl['window_with_ztf_phys'] = fl['with_ztf_phys'] & (d >= 70) & (d <= 280)
        fl.reset_index().to_csv(os.path.join(a.out, 'test_flags_phys.csv'), index=False)
        print(fl[~fl.exclude][['with_ztf_phys', 'window_with_ztf_phys']].sum().to_dict())


if __name__ == '__main__':
    main()
