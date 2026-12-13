"""Add ZTF phase-curve physics to a NEO-140 dataset.

For every asteroid with Fink ZTF detections, fit the reduced magnitude against
phase angle with a straight line (g detections shifted to r with the object's
same-night g-r colour, or 0.55 mag when it has none), with iterative 3-sigma
clipping.  Requires >= 8 detections spanning >= 8 deg of phase.  This gives

  beta  : linear phase slope (mag/deg).  Steeper slopes go with darker surfaces
          (Belskaya & Shevchenko 2000; Mahlke et al. 2021), so it is added as one
          more albedo token for the set transformer (index 'phase-slope').
  Hz    : the zero-phase intercept, a second, independent absolute magnitude
          (r band, no opposition effect).  Its offset from V and its systematic
          error are learned by the 'fuse_hz' model, which fuses it with the
          catalogue H by inverse variance.

Writes two datasets:
  OUT_hz.pt   : input tokens unchanged + Hz fields  (tests H fusion alone)
  OUT_phys.pt : + phase-slope tokens + Hz fields     (tests both)
Usage: python augment_physics.py --data dataset_pair.pt --bft ssoBFT.parquet \
           --fink DIR [DIR ...] --pairs ztf_pairs.csv --out PREFIX
"""
import argparse, glob, os
import numpy as np, pandas as pd, torch

BETA0, BETA_SD = 0.031, 0.008


def fit_all(fink_dirs, pairs_csv):
    df = pd.concat([pd.read_parquet(f) for d in fink_dirs for f in sorted(glob.glob(os.path.join(d, 'part_*.parquet')))],
                   ignore_index=True)
    for c in ['jd', 'fid', 'mag', 'mag_err', 'phase', 'reduced_mag']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['reduced_mag', 'phase', 'fid', 'mag_err'])
    df['query'] = df['query'].astype(str)
    gr = pd.read_csv(pairs_csv, dtype={'qkey': str}).set_index('qkey')['gr_ztf0']
    rows = []
    for q, g in df.groupby('query'):
        g = g[g.fid.isin([1, 2])]
        c = gr.get(q, np.nan); c = c if np.isfinite(c) else 0.55
        if len(g) < 8 or g.phase.max() - g.phase.min() < 8:
            continue
        m = np.where(g.fid == 1, g.reduced_mag - c, g.reduced_mag)
        w = 1 / np.clip(g.mag_err.to_numpy(), 0.03, None) ** 2
        A = np.stack([np.ones(len(g)), g.phase.to_numpy()], 1)
        keep = np.ones(len(g), bool)
        for _ in range(3):
            sw = np.sqrt(w[keep])
            coef, *_ = np.linalg.lstsq(A[keep] * sw[:, None], m[keep] * sw, rcond=None)
            r = m - A @ coef
            s = max(1.4826 * np.median(np.abs(r[keep])), 0.05)
            keep = np.abs(r) < 3 * s
        # parameter covariance with the residual scatter (rotation, H errors) as the noise level
        Ak = A[keep]
        cov = np.linalg.inv(Ak.T @ Ak) * s ** 2
        rows.append(dict(qkey=q, Hz=coef[0], Hz_err=np.sqrt(cov[0, 0]), beta=coef[1], beta_err=np.sqrt(cov[1, 1]),
                         n=int(keep.sum()), mean_phase=float(g.phase.mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--bft', required=True)
    ap.add_argument('--fink', nargs='+', required=True); ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    F = fit_all(a.fink, a.pairs).set_index('qkey')
    D = torch.load(a.data, weights_only=False)
    b = pd.read_parquet(a.bft, columns=['id', 'number', 'name']).drop_duplicates('id').set_index('id')
    b = b.reindex(pd.Index(np.array(D['name'])))
    qkey = np.where(b['number'].notna(), b['number'].fillna(0).astype('int64').astype(str), b['name'].astype(str))
    pos = {k: i for i, k in enumerate(qkey)}
    N = len(qkey)
    Hz = np.zeros(N, np.float32); Hz_err = np.ones(N, np.float32); has = np.zeros(N, np.float32)
    split = np.array(D['split'])
    hits = [(pos[k], r) for k, r in F.iterrows() if k in pos]
    for i, r in hits:
        Hz[i], Hz_err[i], has[i] = r.Hz, min(r.Hz_err, 1.0), 1.0
    print(f'phase-curve fits: {len(F)}; matched {len(hits)}; by split:',
          pd.Series(split[[i for i, _ in hits]]).value_counts().to_dict())
    print(f'median slope {F.beta.median():.4f} mag/deg, median slope error {F.beta_err.median():.4f}, '
          f'median Hz error {F.Hz_err.median():.3f} mag')
    base = {k: v for k, v in D.items()}
    base.update(Hz=torch.tensor(Hz), Hz_err=torch.tensor(Hz_err), has_hz=torch.tensor(has))
    torch.save(base, a.out + '_hz.pt')
    # phase-slope token: new category in every vocabulary
    P = dict(base)
    tn, tc, mk = P['tok_num'].clone(), P['tok_cat'].clone(), P['mask'].clone()
    vs = dict(P['vocab_sizes'])
    new = {k: vs[k] for k in ['index', 'facility', 'phot_sys', 'technique']}
    vs = {k: v + 1 for k, v in vs.items()}
    added = 0
    for i, r in hits:
        free = np.flatnonzero(~mk[i].numpy())
        if not len(free):
            continue
        j = int(free[0])
        err = max(r.beta_err, 0.002)
        tn[i, j] = torch.tensor([np.clip((r.beta - BETA0) / BETA_SD, -10, 10), np.log10(err / BETA_SD * 0.1),
                                 r.mean_phase / 30.0])
        tc[i, j] = torch.tensor([new['index'], new['facility'], new['phot_sys'], new['technique']])
        mk[i, j] = True; added += 1
    P.update(tok_num=tn, tok_cat=tc, mask=mk, vocab_sizes=vs, ntok=mk.sum(1))
    torch.save(P, a.out + '_phys.pt')
    print(f'phase-slope tokens added: {added}; wrote {a.out}_hz.pt and {a.out}_phys.pt')


if __name__ == '__main__':
    main()
