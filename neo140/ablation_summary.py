"""Set-transformer ablation (Table 6 of the manuscript).

Compares NEO-140 with ZTF phase-curve physics (config fuse_hz, runs5/phys_full_s{0,1,2}) with the
same model in which the set transformer is replaced by per-colour-index summaries (config
fuse_hz_summary, runs7/phys_summary_s{0,1,2}; model.ColourSummary).  Paired bootstrap (500
resamples) of the NLL gain under Eq. (11) (label-convolved, rule A) and without convolution
(rule B), RMSE, window AUC / recall, and single-seed NLLs, on the subsets of Table 6.

Train the ablation:
  for s in 0 1 2; do python train.py --data out/dataset_phys.pt --config fuse_hz_summary --seed $s \
      --threads 1 --out runs7/phys_summary_s$s; done
Usage: python ablation_summary.py SCRATCH OUT.json
"""
import os, sys, json
import numpy as np, torch, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import evaluate as EV
S = sys.argv[1]
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
split = np.array(D['split']); te = np.flatnonzero(split == 'neo_test')
fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(np.array(D['name'])[te]))
keep = ~fl['exclude'].fillna(False).to_numpy(bool)
logD = D['logD'].numpy()[te]; s_lab = D['s_logD'].numpy()[te]; Dm = 10 ** logD
ntok = D['ntok'].numpy()[te]; npair = D['n_pair'].numpy()[te]; fit = fl['with_ztf_phys'].fillna(False).to_numpy(bool)
sv = fl['spitzer_verified'].fillna(False).to_numpy(bool)
# colour tokens other than the phase-slope token (index 35)
ncol = ((D['tok_cat'][..., 0] != 35) & D['mask']).sum(1).numpy()[te]
def ens(cfg, runs):
    v = [np.load(f'{S}/{runs}/{cfg}_s{s}.npy', allow_pickle=True).item()['neo_test'] for s in range(3)]
    n = len(v)
    return dict(p140=np.mean([r['p140'] for r in v], 0), logD_mean=np.mean([r['logD_mean'] for r in v], 0),
                lw=np.concatenate([r['lw'] - np.log(n) for r in v], 1), muD=np.concatenate([r['muD'] for r in v], 1),
                sD=np.concatenate([r['sD'] for r in v], 1))
P = {'set': ens('phys_full', 'runs5'), 'summary': ens('phys_summary', 'runs7')}
win = (Dm >= 70) & (Dm <= 280)
subs = {'all': keep, 'window': keep & win, 'with_colour': keep & (ncol > 0), 'no_colour': keep & (ncol == 0),
        'with_pair': keep & (npair > 0), 'with_fit': keep & fit, 'fit_no_colour': keep & fit & (ncol == 0),
        'spitzer_verified': keep & sv}
zero = np.zeros_like(s_lab)
rng = np.random.default_rng(0); out = {}
for name, m in subs.items():
    I = np.flatnonzero(m); r = {'n': int(len(I))}
    for rule, sl in [('A', s_lab), ('B', zero)]:
        la = EV.nll_of({k: P['set'][k][I] for k in ('lw', 'muD', 'sD')}, logD[I], sl[I])
        lb = EV.nll_of({k: P['summary'][k][I] for k in ('lw', 'muD', 'sD')}, logD[I], sl[I])
        g = lb - la
        bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(500)]
        r[f'nll_set_{rule}'] = float(la.mean()); r[f'nll_summary_{rule}'] = float(lb.mean())
        r[f'gain_{rule}'] = [float(np.percentile(bs, 2.5)), float(np.median(bs)), float(np.percentile(bs, 97.5))]
    for k in ('set', 'summary'):
        mm = EV.metrics(P[k], logD, s_lab, I)
        r[f'rmse_{k}'] = mm['rmse_logD']; r[f'auc_{k}'] = mm.get('auc'); r[f'recall10_{k}'] = mm.get('recall_at_fpr10'); r[f'ece_{k}'] = mm['ece_soft']
    if name in ('all', 'window'):
        da, dr = [], []
        for _ in range(500):
            J = rng.choice(I, len(I)); a = EV.metrics(P['set'], logD, s_lab, J); b = EV.metrics(P['summary'], logD, s_lab, J)
            da.append(a['auc'] - b['auc']); dr.append(100 * (a['recall_at_fpr10'] - b['recall_at_fpr10']))
        r['auc_gain'] = list(map(float, np.percentile(da, [2.5, 50, 97.5]))); r['recall_gain_per100'] = list(map(float, np.percentile(dr, [2.5, 50, 97.5])))
    out[name] = r
# per-seed NLL (rule A, all) for both
for cfg, runs, k in [('phys_full', 'runs5', 'set'), ('phys_summary', 'runs7', 'summary')]:
    out[f'seed_nll_{k}'] = [float(np.load(f'{S}/{runs}/{cfg}_s{s}.npy', allow_pickle=True).item()['neo_test']['nll'][keep].mean()) for s in range(3)]
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, r in out.items():
    if isinstance(r, list): print(k, np.round(r, 3)); continue
    print(f"{k:17s} n={r['n']:4d} A: set {r['nll_set_A']:+.3f} sum {r['nll_summary_A']:+.3f} gain {np.round(r['gain_A'],3)} | B gain {np.round(r['gain_B'],3)} | rmse {r['rmse_set']:.3f}/{r['rmse_summary']:.3f} auc {r['auc_set']}/{r['auc_summary']} ece {r['ece_set']:.3f}/{r['ece_summary']:.3f}", r.get('auc_gain'), r.get('recall_gain_per100'))
