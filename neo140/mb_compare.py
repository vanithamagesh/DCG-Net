"""Head-to-head with Murray (2023) on main-belt albedos, on one held-out test set.

Murray (2023) predicts NEOWISE visible albedos of main-belt asteroids from proper
elements (a_p, e_p, sin i_p) with an ensemble of six-layer ReLU networks trained
on log10 albedo with an RMSE loss, each net on albedos resampled within their
errors, with early stopping on a 20% validation split.  He reports a mean
absolute error in log10 albedo of 0.182 against 0.291 for a single mean albedo
(37% lower), computed over the fitting sample.

Here all models are scored on the same random 20% of main-belt asteroids
(Hungaria, Phocaea, inner/middle/outer belt, Hilda, Cybele) held out from every
fit:
  mean      : mean log10 albedo of the training asteroids (Murray's reference)
  murray    : re-implementation of Murray's ensemble on (a_p, e_p, sin i_p)
  neo140    : NEO-140 pretraining stage (no NEO fine-tuning), trained on all
              non-NEO asteroids except the held-out ones, in three variants:
                orbit_osc  : standard osculating-orbit features, no colours
                orbit_prop : + proper elements, no colours
                full_prop  : + proper elements + catalogue colours

Parts:
  python mb_compare.py --part murray --data dataset_cat.pt --bft ssoBFT.parquet --out DIR
  python mb_compare.py --part neo140 --config full_prop --seed 0 --data ... --bft ... --out DIR
  python mb_compare.py --part eval --data ... --bft ... --out DIR
"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NEO140, LOG_C
import train as TR

PROP = ['proper_elements.proper_semi_major_axis.value', 'proper_elements.proper_eccentricity.value',
        'proper_elements.proper_sine_inclination.value']
CONFIGS = {'orbit_osc': dict(colour=False, prop=False), 'orbit_prop': dict(colour=False, prop=True),
           'full_prop': dict(colour=True, prop=True)}


def load(a):
    D = torch.load(a.data, weights_only=False)
    b = pd.read_parquet(a.bft, columns=['id', 'class', 'albedo.value', 'albedo.error.max'] + PROP)
    b = b.drop_duplicates('id').set_index('id').reindex(pd.Index(np.array(D['name'])))
    split = np.array(D['split']); cls = b['class'].astype(str)
    mbc = cls.str.startswith('MB') | cls.str.startswith('Hungaria') | cls.str.startswith('Phocaea')
    alb = b['albedo.value'].to_numpy(float)
    ok = (split == 'pretrain') & mbc.to_numpy() & b[PROP[0]].notna().to_numpy() & (alb > 1e-3) & (alb < 1)
    mb = np.flatnonzero(ok)
    rng = np.random.default_rng(0)
    test = np.sort(rng.choice(mb, len(mb) // 5, replace=False))
    train_mb = np.setdiff1d(mb, test)
    P = b[PROP].to_numpy(float)
    err = b['albedo.error.max'].to_numpy(float)
    return D, split, P, alb, err, train_mb, test


def prop_features(P):
    a, e, si = P[:, 0], P[:, 1], P[:, 2]
    has = np.isfinite(a)
    f = np.stack([np.nan_to_num((a - 2.7) / 0.5), np.nan_to_num((e - 0.13) / 0.07),
                  np.nan_to_num((si - 0.14) / 0.09), has.astype(float)], 1)
    return f.astype(np.float32)


# ------------------------------------------------------------------ Murray re-implementation
def murray_net(width=64, n_in=3):
    layers, i = [], n_in
    for _ in range(6):
        layers += [nn.Linear(i, width), nn.ReLU()]; i = width
    return nn.Sequential(*layers, nn.Linear(width, 1))


def part_murray(a):
    D, split, P, alb, err, tr, te = load(a)
    torch.set_num_threads(a.threads)
    X = prop_features(P)[:, :3]
    if a.with_h:                       # control: same network, with H as a fourth input
        X = np.concatenate([X, ((D['H'].numpy() - 15.0) / 4.0)[:, None]], 1)
    X = torch.tensor(X, dtype=torch.float32); y = np.log10(alb)
    preds_te, preds_tr = [], []
    for k in range(a.n_nets):
        rng = np.random.default_rng(100 + k); torch.manual_seed(100 + k)
        # albedo resampled within its error, truncated to (0, 1] (Murray eq. 2)
        mu, sd = alb[tr], np.nan_to_num(err[tr], nan=0.0).clip(0, None)
        draw = mu + sd * rng.standard_normal(len(tr))
        bad = (draw <= 0) | (draw > 1)
        while bad.any():
            draw[bad] = mu[bad] + sd[bad] * rng.standard_normal(bad.sum()); bad = (draw <= 0) | (draw > 1)
        yk = torch.tensor(np.log10(draw), dtype=torch.float32)
        perm = rng.permutation(len(tr)); nv = len(tr) // 5
        fit, val = perm[nv:], perm[:nv]
        net = murray_net(n_in=X.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        best, state, bad_ep = math.inf, None, 0
        Xtr = X[tr]
        for ep in range(a.max_epochs):
            net.train(); p = torch.tensor(rng.permutation(fit))
            for s in range(0, len(p), 1024):
                j = p[s:s + 1024]
                loss = torch.sqrt(((net(Xtr[j]).squeeze(1) - yk[j]) ** 2).mean())
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = torch.sqrt(((net(Xtr[val]).squeeze(1) - yk[val]) ** 2).mean()).item()
            if v < best - 1e-5:
                best, state, bad_ep = v, {kk: vv.clone() for kk, vv in net.state_dict().items()}, 0
            else:
                bad_ep += 1
                if bad_ep >= a.patience:
                    break
        net.load_state_dict(state)
        with torch.no_grad():
            preds_te.append(net(X[te]).squeeze(1).numpy()); preds_tr.append(net(X[tr]).squeeze(1).numpy())
        print(f'murray net {k}: epochs {ep + 1}, val RMSE {best:.4f}', flush=True)
    np.save(os.path.join(a.out, 'murray_h.npy' if a.with_h else 'murray.npy'), dict(te=np.mean(preds_te, 0), tr=np.mean(preds_tr, 0)), allow_pickle=True)


# ------------------------------------------------------------------ NEO-140 pretraining stage
def part_neo140(a):
    D, split, P, alb, err, tr, te = load(a)
    cfg = CONFIGS[a.config]
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
    if cfg['prop']:
        D['orb'] = torch.cat([D['orb'], torch.tensor(prop_features(P))], 1)
    pool = np.setdiff1d(np.flatnonzero(split == 'pretrain'), te)
    pool = torch.tensor(pool)[torch.randperm(len(pool))]
    nv = max(2000, len(pool) // 50)
    model = NEO140(D['orb'].shape[1], D['vocab_sizes'], use_colour=cfg['colour'])
    tag = f'{a.config}_s{a.seed}'
    logf = open(os.path.join(a.out, tag + '.log'), 'w')
    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    TR.run_epochs(model, D, pool[nv:], pool[:nv], a.pre_epochs, 2e-3, 512, 3, log, tag)
    model.eval(); out = dict(lw=[], mu=[], s=[], lwD=[], muD=[], sD=[], nll=[])
    with torch.no_grad():
        for s in range(0, len(te), 4096):
            b = TR.batch(D, torch.tensor(te[s:s + 4096]))
            lw, mu, sd = model.albedo_mixture(b)
            lwD, muD, sD = model.diameter_mixture(b)
            for k, v in zip(out, [lw, mu, sd, lwD, muD, sD, model.nll(b)]):
                out[k].append(v.numpy())
    out = {k: np.concatenate(v, 0) for k, v in out.items()}
    np.save(os.path.join(a.out, tag + '.npy'), out, allow_pickle=True)
    log(f'done {tag}: test NLL {out["nll"].mean():.4f}')


# ------------------------------------------------------------------ evaluation
def mix_median(lw, mu, sd, lo=-3.0, hi=0.2, n=800):
    g = np.linspace(lo, hi, n)
    out = np.empty(len(lw))
    for s in range(0, len(lw), 1000):                      # chunked to bound memory
        sl = slice(s, s + 1000)
        cdf = (np.exp(lw[sl])[:, :, None] * norm.cdf((g[None, None] - mu[sl][:, :, None]) / sd[sl][:, :, None])).sum(1)
        out[sl] = g[np.argmax(cdf >= 0.5, axis=1)]
    return out


def gauss_nll(y, mu, s):
    return 0.5 * ((y - mu) / s) ** 2 + np.log(s * math.sqrt(2 * math.pi))


def part_eval(a):
    D, split, P, alb, err, tr, te = load(a)
    y = np.log10(alb[te]); logD = D['logD'].numpy()[te]; sD_lab = D['s_logD'].numpy()[te]; H = D['H'].numpy()[te]
    Dm = 10 ** logD
    res, pts = {}, {}
    m0 = np.log10(alb[tr]).mean()
    pts['Mean albedo (Murray reference)'] = np.full(len(te), m0)
    M = np.load(os.path.join(a.out, 'murray.npy'), allow_pickle=True).item()
    pts['Murray (2023) re-implementation'] = M['te']
    if os.path.exists(os.path.join(a.out, 'murray_h.npy')):
        Mh = np.load(os.path.join(a.out, 'murray_h.npy'), allow_pickle=True).item()
        pts['Murray re-implementation + H input'] = Mh['te']
    y_tr = np.log10(alb[tr])
    insample = dict(mae_mean=float(np.abs(y_tr - y_tr.mean()).mean()), mae_murray=float(np.abs(y_tr - M['tr']).mean()))
    nll = {}
    # Murray / mean converted to diameter with a Gaussian of the training residual width
    ctrl = [('Mean albedo (Murray reference)', np.full(len(tr), m0)), ('Murray (2023) re-implementation', M['tr'])]
    if 'Murray re-implementation + H input' in pts:
        ctrl.append(('Murray re-implementation + H input', Mh['tr']))
    for k, p_tr in ctrl:
        logD_tr = D['logD'].numpy()[tr]; H_tr = D['H'].numpy()[tr]
        r_tr = logD_tr - (LOG_C - 0.5 * p_tr - H_tr / 5)
        s = np.std(r_tr)
        mu = LOG_C - 0.5 * pts[k] - H / 5
        nll[k] = gauss_nll(logD, mu, np.sqrt(s ** 2 + sD_lab ** 2))
    names = {'orbit_osc': 'NEO-140, orbit only (osculating)', 'orbit_prop': 'NEO-140, orbit + proper elements',
             'full_prop': 'NEO-140, orbit + proper elements + colours'}
    for c, nm in names.items():
        runs = [np.load(os.path.join(a.out, f'{c}_s{s}.npy'), allow_pickle=True).item() for s in range(3)
                if os.path.exists(os.path.join(a.out, f'{c}_s{s}.npy'))]
        if not runs:
            continue
        n = len(runs)
        lw = np.concatenate([r['lw'] - np.log(n) for r in runs], 1); mu = np.concatenate([r['mu'] for r in runs], 1)
        sd = np.concatenate([r['s'] for r in runs], 1)
        pts[nm] = mix_median(lw, mu, sd)
        lwD = np.concatenate([r['lwD'] - np.log(n) for r in runs], 1); muD = np.concatenate([r['muD'] for r in runs], 1)
        sDD = np.concatenate([r['sD'] for r in runs], 1)
        var = sDD ** 2 + sD_lab[:, None] ** 2
        lp = lwD - 0.5 * ((logD[:, None] - muD) ** 2 / var + np.log(2 * math.pi * var))
        nll[nm] = -np.logaddexp.reduce(lp, 1)
        res.setdefault('_seeds', {})[nm] = n
    mae0 = np.abs(y - pts['Mean albedo (Murray reference)'])
    rng = np.random.default_rng(1); B = rng.integers(0, len(te), (1000, len(te)))
    subsets = {'all': np.ones(len(te), bool), 'D < 5 km': Dm < 5000, 'D >= 5 km': Dm >= 5000}
    table = []
    for k, p in pts.items():
        e = np.abs(y - p)
        row = dict(model=k)
        for sn, sm in subsets.items():
            row[f'mae_{sn}'] = float(e[sm].mean())
            row[f'red_{sn}'] = float(1 - e[sm].mean() / mae0[sm].mean())
        rb = 1 - e[B].mean(1) / mae0[B].mean(1)
        row['red_ci'] = [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]
        if k in nll:
            row['nll_D'] = float(nll[k].mean())
        mu_point = LOG_C - 0.5 * p - H / 5
        row['rmse_logD'] = float(np.sqrt(np.mean((mu_point - logD) ** 2)))
        table.append(row)
    # paired bootstrap: best NEO-140 vs Murray, on MAE
    em = np.abs(y - pts['Murray (2023) re-implementation'])
    pair = {}
    for k in pts:
        if k.startswith('NEO-140') or k.endswith('+ H input'):
            d = em[B].mean(1) - np.abs(y - pts[k])[B].mean(1)
            pair[k] = dict(mae_gain=[float(np.percentile(d, q)) for q in (2.5, 50, 97.5)])
            if k in nll:
                dn = nll['Murray (2023) re-implementation'][B].mean(1) - nll[k][B].mean(1)
                pair[k]['nll_gain'] = [float(np.percentile(dn, q)) for q in (2.5, 50, 97.5)]
    out = dict(n_train=int(len(tr)), n_test=int(len(te)), n_test_small=int((Dm < 5000).sum()), insample_murray=insample,
               table=table, vs_murray=pair, seeds=res.get('_seeds', {}))
    json.dump(out, open(os.path.join(a.out, 'mb_results.json'), 'w'), indent=1)
    print(f'train {len(tr)}  test {len(te)} (D<5 km: {(Dm < 5000).sum()})')
    print(f'in-sample (Murray protocol): mean-albedo MAE {insample["mae_mean"]:.3f}, Murray MAE {insample["mae_murray"]:.3f}, '
          f'reduction {100 * (1 - insample["mae_murray"] / insample["mae_mean"]):.1f}%')
    for r in table:
        print(f'{r["model"]:46s} MAE {r["mae_all"]:.3f}  reduction {100 * r["red_all"]:5.1f}% '
              f'[{100 * r["red_ci"][0]:.1f}, {100 * r["red_ci"][1]:.1f}]  D<5km {100 * r["red_D < 5 km"]:5.1f}%  '
              f'D>=5km {100 * r["red_D >= 5 km"]:5.1f}%  RMSE logD {r["rmse_logD"]:.3f}  NLL {r.get("nll_D", float("nan")):.3f}')
    for k, v in pair.items():
        print('vs Murray', k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['murray', 'neo140', 'eval'])
    ap.add_argument('--data', required=True); ap.add_argument('--bft', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--config', default='full_prop', choices=list(CONFIGS)); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2); ap.add_argument('--pre-epochs', type=int, default=6)
    ap.add_argument('--n-nets', type=int, default=5); ap.add_argument('--max-epochs', type=int, default=150)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--with-h', action='store_true', help='murray part: add H as an input (control)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {'murray': part_murray, 'neo140': part_neo140, 'eval': part_eval}[a.part](a)


if __name__ == '__main__':
    main()
