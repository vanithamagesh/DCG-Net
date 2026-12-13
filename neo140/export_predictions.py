"""Export per-object test predictions of the main models to one CSV.

For each of the 885 test NEOs: name, H, infrared diameter and its log10 error, subset flags,
and for each model the predictive median diameter with its 16th and 84th percentiles (for the
true diameter, before label noise) and P(D > 140 m).
Usage: python export_predictions.py SCRATCH OUT.csv
"""
import sys, os
import numpy as np, pandas as pd, torch
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures as F, evaluate as EV

S, OUT = sys.argv[1], sys.argv[2]
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
Dp = torch.load(f'{S}/out/dataset_pair.pt', weights_only=False)
split = np.array(D['split']); ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
te = ix['neo_test']
base = {k: f(te) for k, f in EV.baselines(Dp, ix).items()}
P = F.load_preds(D, te, [f'{S}/{r}' for r in ['runs4', 'runs5', 'runs6', 'runs_orbit', 'runs2']])
models = {'fixed014': base['fixed_0.14'], 'gbm': base['avgcol_gbm'], 'orbit_only': P['orbit_only'],
          'neo140_catalogue': P['catonly_full'], 'neo140_pair': P['pair_full'], 'neo140_phys': P['phys_full'],
          'tabpfn_phys': P['tabpfn_avg_phys_neo']}


def quantile(p, q, lo=0.0, hi=5.5, n=60):
    w = np.exp(np.asarray(p['lw'], np.float64)); mu = np.asarray(p['muD'], np.float64); sd = np.asarray(p['sD'], np.float64)
    a = np.full(len(w), lo); b = np.full(len(w), hi)
    for _ in range(n):                                   # bisection on the mixture CDF in log10 D (m)
        m = 0.5 * (a + b)
        c = (w * norm.cdf((m[:, None] - mu) / sd)).sum(1)
        a, b = np.where(c < q, m, a), np.where(c < q, b, m)
    return 0.5 * (a + b)


fl = pd.read_csv(f'{S}/out/test_flags_phys.csv')
out = pd.DataFrame({'name': np.array(D['name'])[te], 'H': D['H'].numpy()[te],
                    'D_IR_m': 10 ** D['logD'].numpy()[te].astype(np.float64), 'sigma_log10D_IR': D['s_logD'].numpy()[te]})
out = out.merge(fl, on='name', how='left')
for k, p in models.items():
    for q, lab in [(0.16, 'p16'), (0.5, 'median'), (0.84, 'p84')]:
        out[f'{k}_D_{lab}_m'] = np.round(10 ** quantile(p, q), 1)
    out[f'{k}_P140'] = np.round(np.asarray(p['p140'], np.float64), 4)
mix = dict(lw=np.concatenate([np.asarray(models['neo140_phys']['lw'], np.float64) - np.log(2),
                              np.asarray(models['tabpfn_phys']['lw'], np.float64) - np.log(2)], 1),
           muD=np.concatenate([models['neo140_phys']['muD'], models['tabpfn_phys']['muD']], 1),
           sD=np.concatenate([models['neo140_phys']['sD'], models['tabpfn_phys']['sD']], 1))
for q, lab in [(0.16, 'p16'), (0.5, 'median'), (0.84, 'p84')]:
    out[f'mixture_D_{lab}_m'] = np.round(10 ** quantile(mix, q), 1)
out['mixture_P140'] = np.round(0.5 * (out['neo140_phys_P140'] + out['tabpfn_phys_P140']), 4)
out['D_IR_m'] = out['D_IR_m'].round(1)
out.to_csv(OUT, index=False)
print(f'wrote {OUT}: {len(out)} objects, {out.shape[1]} columns')
