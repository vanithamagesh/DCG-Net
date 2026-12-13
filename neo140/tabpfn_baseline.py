"""TabPFN v2 baseline (Hollmann et al. 2025) for NEO diameters.

A pretrained tabular foundation model predicts the implied log albedo
l = 2 (log10 1329 km - H/5 - log10 D) from the averaged-colour features of the
gradient-boosting baseline (18 orbit features + mean standardised colour for the
8 most common colour indices), optionally with the ZTF phase-curve features
(slope, H_z - H). TabPFN returns a full predictive distribution as a histogram
("bar distribution") over l. Each bar is converted to a Gaussian in log D with the
bar's mean and variance, so the prediction has the same mixture format as NEO-140
and is scored by evaluate.py exactly like the other models.

Usage: python tabpfn_baseline.py --data dataset_phys.pt --features avg|avg_phys
       --context mixed|neo --seed 0 --out RUNDIR
"""
import argparse, os, time
import numpy as np, torch
from scipy.special import log_softmax
from scipy.stats import norm
from model import LOG_C

LOG140 = np.log10(140.0)
BETA0, BETA_SD = 0.031, 0.008          # slope-token standardisation used by augment_physics.py


def features(D, with_phys):
    cat = D['tok_cat'][..., 0].numpy(); z = D['tok_num'][..., 0].numpy(); msk = D['mask'].numpy()
    # dataset_phys.pt (augment_physics.py) appends the phase-slope token as the last colour-index category
    is_slope = (cat == D['vocab_sizes']['index'] - 1) & msk
    assert is_slope.any(1).sum() == int((D['has_hz'].numpy() > 0).sum()), 'expects dataset_phys.pt'
    col = msk & ~is_slope
    top = [k for k, _ in sorted(((k, (cat[col] == k).sum()) for k in np.unique(cat[col])), key=lambda t: -t[1])][:8]
    feats = [D['orb'].numpy()]
    for k in top:
        sel = col & (cat == k); cnt = sel.sum(1)
        feats.append(np.where(cnt > 0, (z * sel).sum(1) / np.maximum(cnt, 1), np.nan)[:, None])
    if with_phys:
        has_s = is_slope.any(1)
        beta = np.where(has_s, BETA0 + BETA_SD * (z * is_slope).sum(1), np.nan)
        has = D['has_hz'].numpy() > 0
        dH = np.where(has, D['Hz'].numpy() - D['H'].numpy(), np.nan)
        feats += [beta[:, None], dH[:, None]]
    return np.concatenate(feats, 1).astype(np.float32)


def to_mixture(out, H):
    """Bar distribution over l -> Gaussian mixture over log D (one component per bar)."""
    b = out['criterion'].borders.cpu().numpy().astype(np.float64)
    lw = log_softmax(out['logits'].cpu().numpy().astype(np.float64), axis=1)
    c, w = 0.5 * (b[1:] + b[:-1]), np.diff(b)
    muD = LOG_C - 0.5 * c[None] - H[:, None] / 5.0
    sD = np.broadcast_to(0.5 * w[None] / np.sqrt(12.0), muD.shape)
    keep = lw.max(0) > -30                                   # drop bars with negligible mass for every object
    lw, muD, sD = lw[:, keep], muD[:, keep], np.ascontiguousarray(sD[:, keep])
    lw = lw - np.logaddexp.reduce(lw, axis=1, keepdims=True)
    p = np.exp(lw)
    return dict(lw=lw.astype(np.float32), muD=muD.astype(np.float32), sD=sD.astype(np.float32),
                logD_mean=(p * muD).sum(1), p140=(p * norm.sf(LOG140, muD, sD)).sum(1),
                mean_l=np.asarray(out['mean']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--features', choices=['avg', 'avg_phys'], default='avg')
    ap.add_argument('--context', choices=['mixed', 'neo'], default='mixed'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-context', type=int, default=10000); ap.add_argument('--n-estimators', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--chunk', type=int, default=1000); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.environ.setdefault('TABPFN_ALLOW_CPU_LARGE_DATASET', '1')   # CPU-only machine; slow but permitted
    from tabpfn import TabPFNRegressor
    torch.set_num_threads(a.threads)
    D = torch.load(a.data, weights_only=False)
    split = np.array(D['split']); ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
    H = D['H'].numpy().astype(np.float64); logD = D['logD'].numpy().astype(np.float64)
    l = 2 * (LOG_C - H / 5 - logD)
    X = features(D, a.features == 'avg_phys')
    rng = np.random.default_rng(a.seed)
    neo = np.concatenate([ix['neo_train'], ix['neo_val']])
    ctx = neo if a.context == 'neo' else np.concatenate([neo, rng.choice(ix['pretrain'], a.n_context - len(neo), replace=False)])
    tag = f'tabpfn_{a.features}_{a.context}'
    print(f'{tag} seed {a.seed}: {X.shape[1]} features, context {len(ctx)} objects ({len(neo)} NEOs)', flush=True)
    t = time.time()
    m = TabPFNRegressor(n_estimators=a.n_estimators, device='cpu', random_state=a.seed)
    m.fit(X[ctx], l[ctx])
    res = {}
    for sp in ['neo_val', 'neo_test']:
        I = ix[sp]
        parts = [m.predict(X[I[j:j + a.chunk]], output_type='full') for j in range(0, len(I), a.chunk)]
        out = dict(criterion=parts[0]['criterion'], logits=torch.cat([q['logits'] for q in parts]),
                   mean=np.concatenate([np.asarray(q['mean']) for q in parts]))
        mix = to_mixture(out, H[I])
        crit, lg = out['criterion'], out['logits']
        nll_l = crit(lg, torch.tensor(l[I], dtype=lg.dtype)).detach().cpu().numpy()
        mix['nll_direct'] = nll_l - np.log(2.0)           # density of the measured log D (|dl/dy| = 2)
        mix['idx'] = I
        p = np.exp(mix['lw'].astype(np.float64))
        chk = np.abs((p * 2 * (LOG_C - H[I, None] / 5 - mix['muD'])).sum(1) - mix['mean_l']).max()
        print(f'  {sp}: {len(I)} objects, {mix["lw"].shape[1]} bars kept, |mean(bars) - TabPFN mean| <= {chk:.4f}, '
              f'direct NLL {mix["nll_direct"].mean():.3f} ({time.time() - t:.0f}s)', flush=True)
        res[sp] = mix
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, f'{tag}_s{a.seed}.npy'), res, allow_pickle=True)


if __name__ == '__main__':
    main()
