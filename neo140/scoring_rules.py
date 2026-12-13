"""Score every model's predictive density of the measured log diameter under two rules.

Rule A (Eq. 11 of the manuscript): the model's density is convolved with the reported label
error before scoring. Rule B: no convolution. TabPFN and the residual-width baselines are
trained on noisy labels, so their densities already include label noise and Rule A counts it
twice; NEO-140 models the true diameter, so Rule B understates its width. Reporting both brackets
the comparison. Also reports central-interval coverage (calibration) under each rule.
Usage: python scoring_rules.py SCRATCH
"""
import sys, os, json
import numpy as np, pandas as pd, torch
from scipy.special import logsumexp
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures as F, evaluate as EV

S = sys.argv[1]
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
split = np.array(D['split']); ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
te = ix['neo_test']
fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(np.array(D['name'])[te]))
keep = ~fl['exclude'].fillna(False).to_numpy(bool); ph = fl['with_ztf_phys'].fillna(False).to_numpy(bool)
y = D['logD'].numpy()[te].astype(np.float64); s = D['s_logD'].numpy()[te].astype(np.float64)
d = 10 ** D['logD'].numpy()[te]; win = (d >= 70) & (d <= 280)   # float32, as in evaluate.py (178 objects)
Dp = torch.load(f'{S}/out/dataset_pair.pt', weights_only=False)   # baselines exactly as in Table 2
assert list(Dp['name']) == list(D['name'])
base = {k: f(te) for k, f in EV.baselines(Dp, ix).items()}
preds = F.load_preds(D, te, [f'{S}/{r}' for r in ['runs4', 'runs5', 'runs6']])
models = {'Fixed albedo 0.14': base['fixed_0.14'], 'Averaged colours + GBM': base['avgcol_gbm'],
          'NEO-140, + ZTF pair colour': preds['pair_full'], 'NEO-140, + ZTF phase-curve physics': preds['phys_full']}
for k, nm in [('tabpfn_avg_neo', 'TabPFN v2, averaged colours (NEO context)'),
              ('tabpfn_avg_phys_neo', 'TabPFN v2, + phase-curve features (NEO context)'),
              ('tabpfn_avg_phys_mixed', 'TabPFN v2, + phase-curve features (mixed context)')]:
    if k in preds:
        models[nm] = preds[k]


def mix(a, b):
    """Equal-weight mixture of two predictive mixtures."""
    return dict(lw=np.concatenate([np.asarray(a['lw'], np.float64) - np.log(2), np.asarray(b['lw'], np.float64) - np.log(2)], 1),
                muD=np.concatenate([a['muD'], b['muD']], 1), sD=np.concatenate([a['sD'], b['sD']], 1),
                logD_mean=0.5 * (np.asarray(a['logD_mean']) + np.asarray(b['logD_mean'])),
                p140=0.5 * (np.asarray(a['p140']) + np.asarray(b['p140'])))


if 'tabpfn_avg_phys_neo' in preds:
    models['Ensemble: phase-curve NEO-140 + TabPFN (NEO context)'] = mix(preds['phys_full'], preds['tabpfn_avg_phys_neo'])


def nll(p, conv):
    v = np.asarray(p['sD'], np.float64) ** 2 + (s[:, None] ** 2 if conv else 0.0)
    lp = np.asarray(p['lw'], np.float64) - 0.5 * ((y[:, None] - p['muD']) ** 2 / v + np.log(2 * np.pi * v))
    return -logsumexp(lp, axis=1)


def pit(p, conv):
    v = np.asarray(p['sD'], np.float64) ** 2 + (s[:, None] ** 2 if conv else 0.0)
    return (np.exp(np.asarray(p['lw'], np.float64)) * norm.cdf((y[:, None] - p['muD']) / np.sqrt(v))).sum(1)


subs = {'all': keep, 'window': keep & win, 'with fit': keep & ph, 'without fit': keep & ~ph}
ref = 'NEO-140, + ZTF phase-curve physics'
rng = np.random.default_rng(0)
B = {k: rng.integers(0, m.sum(), (500, m.sum())) for k, m in subs.items()}
out = {}
for rule, conv in [('A (label-convolved, Eq. 11)', True), ('B (not convolved)', False)]:
    print(f'== Rule {rule}')
    L = {k: nll(p, conv) for k, p in models.items()}
    for k, p in models.items():
        u = pit(p, conv)[keep]
        row = {sn: float(L[k][m].mean()) for sn, m in subs.items()}
        row['cov68'] = float(np.mean(np.abs(u - 0.5) < 0.34)); row['cov95'] = float(np.mean(np.abs(u - 0.5) < 0.475))
        if k != ref:
            for sn, m in subs.items():
                g = (L[ref] - L[k])[m][B[sn]].mean(1)          # positive = model k better than the reference
                row[f'gain_vs_ref_{sn}'] = [float(np.percentile(g, q)) for q in (2.5, 50, 97.5)]
        out.setdefault(rule, {})[k] = row
        gains = '  '.join(f"{sn} {row[f'gain_vs_ref_{sn}'][1]:+.3f} [{row[f'gain_vs_ref_{sn}'][0]:+.3f}, {row[f'gain_vs_ref_{sn}'][2]:+.3f}]"
                          for sn in subs) if k != ref else '(reference)'
        print(f"  {k:50s} NLL all {row['all']:+.3f} window {row['window']:+.3f} fit {row['with fit']:+.3f} "
              f"| cov68 {row['cov68']:.2f} cov95 {row['cov95']:.2f}\n      gain vs phase-curve NEO-140: {gains}")
for k, p in models.items():
    e = np.asarray(p['logD_mean']) - y
    print(f'  RMSE {k:50s} all {np.sqrt(np.mean(e[keep] ** 2)):.3f}  fit {np.sqrt(np.mean(e[keep & ph] ** 2)):.3f}')
for k, p in models.items():
    for sn in ['all', 'window']:
        r = EV.metrics(p, y, s, np.flatnonzero(subs[sn]))
        out.setdefault('decision', {}).setdefault(k, {})[sn] = r
        print(f"  decision {k:50s} {sn:6s} AUC {r.get('auc', float('nan')):.3f} recall {r.get('recall_at_fpr10', float('nan')):.3f} "
              f"Brier {r['brier_soft']:.3f} ECE {r['ece_soft']:.3f} MFE {100 * r['median_frac_err']:.0f}%")
json.dump(out, open(f'{S}/out/scoring_rules.json', 'w'), indent=1)
