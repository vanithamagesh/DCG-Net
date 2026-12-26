"""Metrics that match those reported in related studies, for Table 10 of the manuscript.

Mean absolute error in log10 albedo relative to a constant mean log albedo, as in Murray (2023),
and the robust fractional size scatter sigma_G = 0.741 IQR of ln(D_pred / D_IR), for comparison
with the size precision quoted by Ivezic & Ivezic (2020). Usage: python compare_literature.py SCRATCH
"""
import sys, numpy as np, pandas as pd, torch, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import figures as F, evaluate as EV
from model import LOG_C
S = sys.argv[1]
D = torch.load(f'{S}/out/dataset_pair.pt', weights_only=False)
split = np.array(D['split']); ix = {s: np.flatnonzero(split == s) for s in ['pretrain','neo_train','neo_val','neo_test']}
te = ix['neo_test']; names = np.array(D['name'])[te]
fl = pd.read_csv(f'{S}/out/test_flags.csv').set_index('name')
keep = ~fl['exclude'].reindex(pd.Index(names)).fillna(False).to_numpy(bool)
base = {k: f(te) for k, f in EV.baselines(D, ix).items()}
preds = F.load_preds(D, te, [f'{S}/{r}' for r in ['runs2','runs4','runs_orbit','runs5','runs6','runs8']])
H = D['H'].numpy()[te]; y = D['logD'].numpy()[te]
ntok = D['ntok'].numpy()[te]; be = D['best_err'].numpy()[te] if 'best_err' in D else None
lp_true = 2 * (LOG_C - H / 5 - y)
ptr = 10 ** (2 * (LOG_C - D['H'].numpy()[ix['neo_train']] / 5 - D['logD'].numpy()[ix['neo_train']]))
models = {'Fixed 0.14': base['fixed_0.14'], 'Population mixture': base['pop_mixture'], 'Averaged colours + GBM': base['avgcol_gbm'],
          'Orbit prior only': preds['orbit_only'], 'NEO-140 catalogue': preds['catonly_full'], 'NEO-140 + pair': preds['pair_full']}
if 'phys_full' in preds: models['NEO-140 + ZTF physics'] = preds['phys_full']
if 'tabpfn_avg_phys_neo' in preds: models['TabPFN + phase curve'] = preds['tabpfn_avg_phys_neo']
if 'cf_mix_flag' in preds: models['NEO-140, cross-fitted + flag'] = preds['cf_mix_flag']
subs = {'all': keep, 'with photometry': keep & (ntok > 0)}
if be is not None:
    subs['precise colour (best err<0.05)'] = keep & (ntok > 0) & (np.nan_to_num(be, nan=9) < 0.05)
const_med = np.median(ptr)
log_mean = np.mean(np.log10(ptr))          # Murray (2023) reference: mean log10 albedo
out = {}
for sn, m in subs.items():
    print(f'== {sn}: n={m.sum()}')
    pt = 10 ** lp_true[m]
    mae_const = np.mean(np.abs(const_med - pt)); mael_const = np.mean(np.abs(log_mean - np.log10(pt)))
    for k, p in models.items():
        yh = np.asarray(p['logD_mean'])[m]
        ph = 10 ** (2 * (LOG_C - H[m] / 5 - yh))
        mae = np.mean(np.abs(ph - pt)); mael = np.mean(np.abs(np.log10(ph) - np.log10(pt)))
        r = np.log(10 ** (yh - y[m]))
        sig_g = 0.7413 * (np.percentile(r, 75) - np.percentile(r, 25))
        rms = np.sqrt(np.mean(r ** 2))
        print(f'  {k:26s} albedo MAE {mae:.3f} (vs median-albedo {mae_const:.3f}: {100*(1-mae/mae_const):+.0f}%)  '
              f'logp MAE {mael:.3f} (vs mean log albedo {mael_const:.3f}: {100*(1-mael/mael_const):+.0f}%)  size scatter sigmaG {100*sig_g:.0f}%  rms {100*rms:.0f}%')
        out[(sn, k)] = dict(n=int(m.sum()), mae=mae, red=1 - mae / mae_const, mael=mael, redl=1 - mael / mael_const, sigg=sig_g, rms=rms)
    print(f'  median training albedo {const_med:.3f}')
