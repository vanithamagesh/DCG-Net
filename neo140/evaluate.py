"""Evaluate trained configs and baselines on held-out NEOs (Spitzer/other diameters).

Baselines
  fixed_0.14   : D from H with albedo 0.14; Gaussian scatter fitted on NEOWISE NEOs
  pop_mixture  : 3-component albedo mixture fitted to NEOWISE NEOs (no per-object info)
  avgcol_gbm   : gradient boosting on orbit + *averaged* colours per index
                 (the Moeyens/Ivezic-style approach), Gaussian scatter from validation

Metrics (per subset: all test NEOs, 70-280 m window, objects with colours)
  NLL of the infrared log10 D (with its uncertainty), RMSE in log10 D,
  median fractional diameter error, ROC AUC and recall at 10% false-positive
  rate for D > 140 m, Brier score and expected calibration error against soft
  labels P(D_IR > 140 m).  Bootstrap 95% intervals over objects.
"""
import argparse, glob, json, math, os
import numpy as np, torch
from scipy.stats import norm
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, roc_curve

LOG_C = math.log10(1329e3); LOG140 = math.log10(140.0)


def gauss_pred(mu, s, D, idx):
    """Gaussian predictive in log10 D -> dict like model output."""
    return dict(p140=norm.sf(LOG140, mu, s), logD_mean=mu,
                lw=np.zeros((len(mu), 1)), muD=mu[:, None], sD=np.broadcast_to(s, mu.shape)[:, None].copy())


def nll_of(pred, logD, s_lab):
    var = pred['sD'] ** 2 + s_lab[:, None] ** 2
    lp = pred['lw'] - 0.5 * ((logD[:, None] - pred['muD']) ** 2 / var + np.log(2 * np.pi * var))
    return -logsumexp(lp, axis=1)


def baselines(D, ix):
    H = D['H'].numpy(); logD = D['logD'].numpy(); tr, va = ix['neo_train'], ix['neo_val']
    out = {}
    # fixed albedo
    mu = LOG_C - 0.5 * math.log10(0.14) - H / 5
    s = np.std(logD[tr] - mu[tr])
    out['fixed_0.14'] = lambda I: gauss_pred(mu[I], np.full(len(I), s), D, I)
    # population mixture over log albedo
    lp = 2 * (LOG_C - H / 5 - logD)
    g = GaussianMixture(3, random_state=0).fit(lp[tr, None])
    w, m, sd = np.log(g.weights_), g.means_[:, 0], np.sqrt(g.covariances_[:, 0, 0])
    def pop(I):
        muD = LOG_C - 0.5 * m[None] - H[I, None] / 5
        sD = np.broadcast_to(0.5 * sd[None], muD.shape).copy()
        ww = np.broadcast_to(w[None], muD.shape).copy()
        p = (np.exp(ww) * norm.sf(LOG140, muD, sD)).sum(1)
        return dict(p140=p, logD_mean=(np.exp(ww) * muD).sum(1), lw=ww, muD=muD, sD=sD)
    out['pop_mixture'] = pop
    # averaged colours + gradient boosting
    cat = D['tok_cat'][..., 0].numpy(); z = D['tok_num'][..., 0].numpy(); msk = D['mask'].numpy()
    top = [k for k, _ in sorted(((k, (cat[msk] == k).sum()) for k in np.unique(cat[msk])), key=lambda t: -t[1])][:8]
    feats = [D['orb'].numpy()]
    for k in top:
        sel = msk & (cat == k)
        cnt = sel.sum(1)
        mean = np.where(cnt > 0, (z * sel).sum(1) / np.maximum(cnt, 1), np.nan)
        feats.append(mean[:, None])
    X = np.concatenate(feats, 1)
    rng = np.random.default_rng(0)
    pt = ix['pretrain']; pt = rng.choice(pt, min(60000, len(pt)), replace=False)
    fit_idx = np.concatenate([pt, tr])
    wts = np.where(np.isin(fit_idx, tr), 20.0, 1.0)            # up-weight NEOs
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
    gbm.fit(X[fit_idx], lp[fit_idx], sample_weight=wts)
    def gb(I):
        muD = LOG_C - 0.5 * gbm.predict(X[I]) - H[I] / 5
        return dict(muD=muD)
    s_gb = np.std(logD[va] - gb(va)['muD'])
    out['avgcol_gbm'] = lambda I: gauss_pred(gb(I)['muD'], np.full(len(I), s_gb), D, I)
    return out


def metrics(p, logD, s_lab, I_sub):
    y_soft = norm.sf(LOG140, logD, s_lab)
    y = (logD > LOG140).astype(int)
    r = {'n': int(len(I_sub))}
    q = {k: (v[I_sub] if isinstance(v, np.ndarray) and v.shape[0] == len(logD) else v) for k, v in p.items()}
    r['nll'] = float(nll_of(q, logD[I_sub], s_lab[I_sub]).mean())
    err = q['logD_mean'] - logD[I_sub]
    r['rmse_logD'] = float(np.sqrt(np.mean(err ** 2)))
    r['median_frac_err'] = float(np.median(np.abs(10 ** err - 1)))
    yy, pp = y[I_sub], q['p140']
    if 0 < yy.sum() < len(yy):
        r['auc'] = float(roc_auc_score(yy, pp))
        fpr, tpr, _ = roc_curve(yy, pp)
        r['recall_at_fpr10'] = float(np.interp(0.10, fpr, tpr))
    r['brier_soft'] = float(np.mean((pp - y_soft[I_sub]) ** 2))
    bins = np.clip((pp * 10).astype(int), 0, 9)
    r['ece_soft'] = float(sum(abs(pp[bins == b].mean() - y_soft[I_sub][bins == b].mean()) * (bins == b).mean()
                              for b in range(10) if (bins == b).any()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--runs', required=True, nargs='+')
    ap.add_argument('--out', required=True); ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--ref', default='full', help='model the bootstrap compares against')
    ap.add_argument('--flags', help="CSV with 'name', optional 'exclude' and boolean subset columns")
    a = ap.parse_args()
    D = torch.load(a.data, weights_only=False)
    split = np.array(D['split'])
    ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
    te = ix['neo_test']
    logD = D['logD'].numpy()[te]; s_lab = D['s_logD'].numpy()[te]
    ntok = D['ntok'].numpy()[te]; Dm = 10 ** logD

    preds = {}
    for name, f in baselines(D, ix).items():
        preds[name] = f(te)
    # trained configs: ensemble over seeds (mixture averaging)
    for f in sorted(f for r in a.runs for f in glob.glob(os.path.join(r, '*_s*.npy'))):
        cfg = os.path.basename(f).rsplit('_s', 1)[0]
        r = np.load(f, allow_pickle=True).item()['neo_test']
        assert (r['idx'] == te).all()
        preds.setdefault(cfg, []).append(r)
    for k, v in list(preds.items()):
        if isinstance(v, list):
            n = len(v)
            preds[k] = dict(p140=np.mean([r['p140'] for r in v], 0), logD_mean=np.mean([r['logD_mean'] for r in v], 0),
                            lw=np.concatenate([r['lw'] - np.log(n) for r in v], 1),
                            muD=np.concatenate([r['muD'] for r in v], 1), sD=np.concatenate([r['sD'] for r in v], 1),
                            n_seeds=n)

    subsets = {'all_test': np.arange(len(te)),
               'window_70_280m': np.flatnonzero((Dm >= 70) & (Dm <= 280)),
               'with_colours': np.flatnonzero(ntok > 0),
               'window_with_colours': np.flatnonzero((Dm >= 70) & (Dm <= 280) & (ntok > 0)),
               'no_colours': np.flatnonzero(ntok == 0)}
    if a.flags:
        import pandas as pd
        fl = pd.read_csv(a.flags).set_index('name')
        tn = pd.Index(np.array(D['name'])[te])
        keep = ~fl['exclude'].reindex(tn).fillna(False).to_numpy(bool) if 'exclude' in fl else np.ones(len(te), bool)
        for c in [c for c in fl.columns if c != 'exclude']:
            flag = fl[c].reindex(tn).fillna(False).to_numpy(bool)
            subsets[c] = np.flatnonzero(flag)
            subsets[c + '_70_280m'] = np.flatnonzero(flag & (Dm >= 70) & (Dm <= 280))
        print(f'excluding {int((~keep).sum())} test objects flagged in {a.flags}')
    if 'n_det' in D:
        ndet = D['n_det'].numpy()[te]; nfit = D['n_fit'].numpy()[te]
        subsets['with_ztf_detections'] = np.flatnonzero(ndet > 0)
        subsets['window_with_ztf_detections'] = np.flatnonzero((Dm >= 70) & (Dm <= 280) & (ndet > 0))
        subsets['with_ztf_fit'] = np.flatnonzero(nfit > 0)
    if 'n_pair' in D:
        npair = D['n_pair'].numpy()[te]
        subsets['with_ztf_pair'] = np.flatnonzero(npair > 0)
        subsets['window_with_ztf_pair'] = np.flatnonzero((Dm >= 70) & (Dm <= 280) & (npair > 0))
    if a.flags:
        subsets = {k: np.intersect1d(v, np.flatnonzero(keep)) for k, v in subsets.items()}
    table = {m: {s: metrics(p, logD, s_lab, I) for s, I in subsets.items()} for m, p in preds.items()}

    # bootstrap differences vs full model
    rng = np.random.default_rng(0)
    comps = {}
    R = a.ref
    if R in preds:
        for other in [k for k in preds if k != R]:
            for s in [x for x in ['all_test', 'window_70_280m', 'with_colours', 'window_with_colours', 'with_ztf_detections', 'with_ztf_pair', 'window_with_ztf_pair', 'spitzer_verified'] if x in subsets]:
                I = subsets[s]; d_nll, d_rec, d_auc = [], [], []
                for _ in range(a.boot):
                    J = rng.choice(I, len(I))
                    mf, mo = metrics(preds[R], logD, s_lab, J), metrics(preds[other], logD, s_lab, J)
                    d_nll.append(mo['nll'] - mf['nll'])
                    if 'recall_at_fpr10' in mf and 'recall_at_fpr10' in mo:
                        d_rec.append(mf['recall_at_fpr10'] - mo['recall_at_fpr10'])
                        d_auc.append(mf['auc'] - mo['auc'])
                ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 50)), float(np.percentile(x, 97.5))] if x else None
                comps[f'{R}_vs_{other}:{s}'] = dict(nll_gain=ci(d_nll), recall_gain_per100=ci([100 * x for x in d_rec]),
                                                     auc_gain=ci(d_auc))
    json.dump(dict(metrics=table, bootstrap_vs_full=comps,
                   n_seeds={k: v.get('n_seeds', 0) for k, v in preds.items()}), open(a.out, 'w'), indent=1)

    cols = ['n', 'nll', 'rmse_logD', 'median_frac_err', 'auc', 'recall_at_fpr10', 'brier_soft', 'ece_soft']
    for s in subsets:
        print(f'\n== {s}')
        print('model'.ljust(14) + ''.join(c[:14].rjust(15) for c in cols))
        for m in table:
            r = table[m][s]
            print(m.ljust(14) + ''.join((f'{r[c]:.3f}' if isinstance(r.get(c), float) else str(r.get(c, '-'))).rjust(15) for c in cols))
    print('\n== bootstrap (full minus other; 2.5/50/97.5 %)')
    for k, v in comps.items():
        print(k, v)


if __name__ == '__main__':
    main()
