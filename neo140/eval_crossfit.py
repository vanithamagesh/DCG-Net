"""Evaluate the cross-fitted fine-tuned models (crossfit_finetune.py) against the reference model.

Three-seed ensembles; paired bootstrap (500 resamples) of the NLL gain over the reference
(phys_full) under Eq. (11) and without label convolution; AUC, recall at 10% FPR and ECE on the
label-defined 70-280 m window and on an H-defined window (20.5 <= H <= 23.5, i.e. 70-280 m at
albedo 0.14), which does not select on the label.
Usage: python eval_crossfit.py SCRATCH OUT.json
"""
import os, sys, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as EV
S = sys.argv[1]
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
split = np.array(D['split']); te = np.flatnonzero(split == 'neo_test')
fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(np.array(D['name'])[te]))
keep = ~fl['exclude'].fillna(False).to_numpy(bool)
y = D['logD'].numpy()[te].astype(np.float64); sl = D['s_logD'].numpy()[te].astype(np.float64)
H = D['H'].numpy()[te]; Dm = 10 ** D['logD'].numpy()[te]          # float32, as in the manuscript
ncol = ((D['tok_cat'][..., 0] != 35) & D['mask']).sum(1).numpy()[te]
fit = fl['with_ztf_phys'].fillna(False).to_numpy(bool); sv = fl['spitzer_verified'].fillna(False).to_numpy(bool)


def ens(path_fmt):
    v = [np.load(path_fmt.format(s), allow_pickle=True).item()['neo_test'] for s in range(3)]
    assert all((r['idx'] == te).all() for r in v)
    n = len(v)
    return dict(p140=np.mean([r['p140'] for r in v], 0), logD_mean=np.mean([r['logD_mean'] for r in v], 0),
                lw=np.concatenate([r['lw'] - np.log(n) for r in v], 1), muD=np.concatenate([r['muD'] for r in v], 1),
                sD=np.concatenate([r['sD'] for r in v], 1))


def mix(*ps):
    n = len(ps)
    return dict(p140=np.mean([p['p140'] for p in ps], 0), logD_mean=np.mean([p['logD_mean'] for p in ps], 0),
                lw=np.concatenate([p['lw'] - np.log(n) for p in ps], 1), muD=np.concatenate([p['muD'] for p in ps], 1),
                sD=np.concatenate([p['sD'] for p in ps], 1))


P = {'reference': ens(f'{S}/runs5/phys_full_s{{}}.npy'),
     'control (NEOWISE-only extra fine-tuning)': ens(f'{S}/runs8/cf_control_s{{}}.npy'),
     'cross-fitted': ens(f'{S}/runs8/cf_mix_s{{}}.npy'),
     'cross-fitted + flag': ens(f'{S}/runs8/cf_mix_flag_s{{}}.npy')}
if os.path.exists(f'{S}/runs6/tabpfn_avg_phys_neo_s0.npy'):
    T = ens(f'{S}/runs6/tabpfn_avg_phys_neo_s{{}}.npy')
    P['TabPFN (+ phase-curve)'] = T
    P['reference + TabPFN'] = mix(P['reference'], T)
    P['cross-fitted + flag + TabPFN'] = mix(P['cross-fitted + flag'], T)
win = (Dm >= 70) & (Dm <= 280)
subs = {'all': keep, 'window_label': keep & win, 'window_H': keep & (H >= 20.5) & (H <= 23.5),
        'with_colour': keep & (ncol > 0), 'no_colour': keep & (ncol == 0), 'with_fit': keep & fit, 'spitzer_verified': keep & sv}
zero = np.zeros_like(sl); rng = np.random.default_rng(0); out = {}
for name, m in subs.items():
    I = np.flatnonzero(m); out[name] = {'n': int(len(I))}
    ref = {r: EV.nll_of({k: P['reference'][k][I] for k in ('lw', 'muD', 'sD')}, y[I], s_[I]) for r, s_ in [('A', sl), ('B', zero)]}
    J = [rng.integers(0, len(I), len(I)) for _ in range(500)]
    for mod, p in P.items():
        q = {k: p[k][I] for k in ('lw', 'muD', 'sD')}
        r = {}
        for rule, s_ in [('A', sl), ('B', zero)]:
            l = EV.nll_of(q, y[I], s_[I]); g = ref[rule] - l
            bs = [g[j].mean() for j in J]
            r[f'nll_{rule}'] = float(l.mean()); r[f'gain_{rule}'] = [float(np.percentile(bs, 2.5)), float(np.median(bs)), float(np.percentile(bs, 97.5))]
        mm = EV.metrics(p, y, sl, I)
        r.update(rmse=mm['rmse_logD'], auc=mm.get('auc'), recall10=mm.get('recall_at_fpr10'), ece=mm['ece_soft'],
                 bias=float(np.median(p['logD_mean'][I] - y[I])))
        if name in ('window_label', 'window_H') and mod != 'reference':
            da, dr = [], []
            for j in J[:300]:
                a_ = EV.metrics(p, y, sl, I[j]); b_ = EV.metrics(P['reference'], y, sl, I[j])
                da.append(a_['auc'] - b_['auc']); dr.append(100 * (a_['recall_at_fpr10'] - b_['recall_at_fpr10']))
            r['auc_gain'] = list(map(float, np.percentile(da, [2.5, 50, 97.5]))); r['recall_gain_per100'] = list(map(float, np.percentile(dr, [2.5, 50, 97.5])))
        out[name][mod] = r
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for name in subs:
    print(f"\n== {name} (n={out[name]['n']})")
    for mod in P:
        r = out[name][mod]
        print(f"{mod:42s} NLL {r['nll_A']:+.3f} gain {r['gain_A'][1]:+.3f} [{r['gain_A'][0]:+.3f},{r['gain_A'][2]:+.3f}] | noconv gain {r['gain_B'][1]:+.3f} [{r['gain_B'][0]:+.3f},{r['gain_B'][2]:+.3f}] | RMSE {r['rmse']:.3f} bias {r['bias']:+.3f} AUC {r['auc'] if r['auc'] is None else round(r['auc'],3)} rec {r['recall10'] if r['recall10'] is None else round(r['recall10'],3)} ECE {r['ece']:.3f}"
              + (f" dAUC {np.round(r['auc_gain'],3)} dRec {np.round(r['recall_gain_per100'],1)}" if 'auc_gain' in r else ''))

# ---- decision ranking against the fixed albedo on H-defined windows (no selection on the label)
ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
B = EV.baselines(D, ix); fx = B['fixed_0.14'](te)
cmp = {'reference': P['reference'], 'cross-fitted + flag': P['cross-fitted + flag'], 'averaged colours + GBM': B['avgcol_gbm'](te)}
if 'TabPFN (+ phase-curve)' in P:
    cmp['TabPFN (+ phase-curve)'] = P['TabPFN (+ phase-curve)']
hw = {}
for lo, hi, note in [(20.5, 23.5, 'pre-specified: 70-280 m at albedo 0.14'), (21.0, 23.0, 'post hoc: narrower')]:
    I = np.flatnonzero(keep & (H >= lo) & (H <= hi)); rng = np.random.default_rng(0); J = [rng.choice(I, len(I)) for _ in range(500)]
    mf = EV.metrics(fx, y, sl, I)
    r = dict(note=note, n=int(len(I)), n_gt140=int((y[I] > EV.LOG140).sum()), fixed=dict(auc=mf['auc'], recall10=mf['recall_at_fpr10']))
    for nm, p in cmp.items():
        m = EV.metrics(p, y, sl, I); da, dr = [], []
        for j in J:
            a_ = EV.metrics(p, y, sl, j); b_ = EV.metrics(fx, y, sl, j)
            da.append(a_['auc'] - b_['auc']); dr.append(100 * (a_['recall_at_fpr10'] - b_['recall_at_fpr10']))
        r[nm] = dict(auc=m['auc'], recall10=m['recall_at_fpr10'], auc_gain_vs_fixed=list(map(float, np.percentile(da, [2.5, 50, 97.5]))),
                     recall_gain_vs_fixed_per100=list(map(float, np.percentile(dr, [2.5, 50, 97.5]))))
    hw[f'H_{lo}_{hi}'] = r
    print(json.dumps(r, indent=0))
out['H_window_vs_fixed'] = hw
json.dump(out, open(sys.argv[2], 'w'), indent=1)
