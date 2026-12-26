"""Selection effect between NEOWISE-labelled and test NEOs, and the metric table for Section 6.13.

1. Implied log10 albedo, 2 (log10 1329 km - H/5 - log10 D), for NEOWISE-labelled NEOs (neo_train + neo_val)
   and test NEOs, by bin of catalogue H; median difference (test - NEOWISE) with a 2000-resample bootstrap.
2. Objects with both a NEOWISE PDS and a warm-Spitzer diameter in ir_labels.csv: median log10(D_Spitzer / D_NEOWISE).
3. Point, probabilistic and decision metrics (Eq. 11 NLL, RMSE, median error, AUC, recall at 10% FPR, Brier, ECE)
   for the baselines, the reference model, TabPFN and the cross-fitted models on all test objects, the H-defined
   window (20.5 <= H <= 23.5) and the label-defined 70-280 m window.
Usage: python selection_check.py SCRATCH OUT.json
"""
import os, sys, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as EV

S = sys.argv[1]
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
split = np.array(D['split']); names = np.array(D['name'])
ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
te = ix['neo_test']
fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(names[te]))
keep = ~fl['exclude'].fillna(False).to_numpy(bool)
H_all = D['H'].numpy().astype(np.float64); y_all = D['logD'].numpy().astype(np.float64)
lp_all = 2 * (EV.LOG_C - H_all / 5 - y_all)
out = {}

# ---- 1. albedo shift by H bin
nw = np.concatenate([ix['neo_train'], ix['neo_val']]); tt = te[keep]
rng = np.random.default_rng(0); shift = {}
for lo, hi in [(-1, 18), (18, 20), (20, 22), (22, 40), (-1, 40)]:
    a = lp_all[tt][(H_all[tt] >= lo) & (H_all[tt] < hi)]; b = lp_all[nw][(H_all[nw] >= lo) & (H_all[nw] < hi)]
    bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(2000)]
    shift[f'H_{lo}_{hi}'] = dict(n_test=int(len(a)), n_neowise=int(len(b)),
                                 median_pV_test=float(10 ** np.median(a)), median_pV_neowise=float(10 ** np.median(b)),
                                 dlogp=float(np.median(a) - np.median(b)), ci=list(map(float, np.percentile(bs, [2.5, 97.5]))))
out['albedo_shift_test_minus_neowise'] = shift

# ---- 2. objects with diameters from both instruments
L = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/labels/ir_labels.csv'))
w = L[L.source == 'NEOWISE_PDS'].groupby('qkey').D_m.first(); s_ = L[L.source != 'NEOWISE_PDS'].groupby('qkey').D_m.first()
both = w.index.intersection(s_.index); r = np.log10(s_[both].to_numpy() / w[both].to_numpy())
bs = [np.median(rng.choice(r, len(r))) for _ in range(2000)]
out['dual_instrument'] = dict(n=int(len(r)), median_log10_spitzer_over_neowise=float(np.median(r)),
                              ci=list(map(float, np.percentile(bs, [2.5, 97.5]))), D_median_m=float(np.median(w[both])))

# ---- 3. metric table
y = y_all[te]; sl = D['s_logD'].numpy()[te].astype(np.float64); H = H_all[te]; Dm = 10 ** D['logD'].numpy()[te]


def ens(fmt):
    v = [np.load(fmt.format(s), allow_pickle=True).item()['neo_test'] for s in range(3)]
    assert all((q['idx'] == te).all() for q in v)
    return mix(*v)


def mix(*ps):
    n = len(ps)
    return dict(p140=np.mean([p['p140'] for p in ps], 0), logD_mean=np.mean([p['logD_mean'] for p in ps], 0),
                lw=np.concatenate([p['lw'] - np.log(n) for p in ps], 1), muD=np.concatenate([p['muD'] for p in ps], 1),
                sD=np.concatenate([p['sD'] for p in ps], 1))


B = EV.baselines(D, ix)
P = {'fixed albedo 0.14': B['fixed_0.14'](te), 'averaged colours + GBM': B['avgcol_gbm'](te),
     'reference': ens(f'{S}/runs5/phys_full_s{{}}.npy'), 'TabPFN (+ phase-curve)': ens(f'{S}/runs6/tabpfn_avg_phys_neo_s{{}}.npy'),
     'control (NEOWISE-only extra fine-tuning)': ens(f'{S}/runs8/cf_control_s{{}}.npy'),
     'cross-fitted': ens(f'{S}/runs8/cf_mix_s{{}}.npy'), 'cross-fitted + flag': ens(f'{S}/runs8/cf_mix_flag_s{{}}.npy')}
P['reference + TabPFN'] = mix(P['reference'], P['TabPFN (+ phase-curve)'])
P['cross-fitted + flag + TabPFN'] = mix(P['cross-fitted + flag'], P['TabPFN (+ phase-curve)'])
subs = {'all': keep, 'window_H': keep & (H >= 20.5) & (H <= 23.5), 'window_label': keep & (Dm >= 70) & (Dm <= 280)}
tab = {}
for sn, m in subs.items():
    I = np.flatnonzero(m); tab[sn] = {}
    for nm, p in P.items():
        q = EV.metrics(p, y, sl, I); q['bias'] = float(np.median(p['logD_mean'][I] - y[I])); tab[sn][nm] = q
out['metrics'] = tab
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('albedo_shift_test_minus_neowise', 'dual_instrument')}, indent=1))
for sn in tab:
    print(f'\n== {sn} (n={tab[sn]["reference"]["n"]})')
    for nm, q in tab[sn].items():
        print(f"{nm:42s} NLL {q['nll']:+.3f} RMSE {q['rmse_logD']:.3f} med {100*q['median_frac_err']:.0f}% AUC {q['auc']:.3f} "
              f"rec {q['recall_at_fpr10']:.3f} Brier {q['brier_soft']:.4f} ECE {q['ece_soft']:.3f} bias {q['bias']:+.3f}")
