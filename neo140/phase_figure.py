"""Figure of the ZTF phase-curve features used by the physics variants of NEO-140.

(a) Linear phase slope against infrared albedo for training and validation NEOs with well-sampled
fits (test objects are not used). (b) Phase curve of one test object with its fit.
Usage: python phase_figure.py --data DATASET.pt --bft BFT.parquet --fink DIR [DIR ...] --pairs PAIRS.csv
       --obj QKEY NAME --out FIG.png
"""
import argparse, glob, os
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from augment_physics import fit_all
from model import LOG_C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--bft', required=True)
    ap.add_argument('--fink', nargs='+', required=True); ap.add_argument('--pairs', required=True)
    ap.add_argument('--obj', nargs=2, required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    F = fit_all(a.fink, a.pairs).set_index('qkey')
    D = torch.load(a.data, weights_only=False)
    b = pd.read_parquet(a.bft, columns=['id', 'number', 'name']).drop_duplicates('id').set_index('id')
    b = b.reindex(pd.Index(np.array(D['name'])))
    qkey = np.where(b['number'].notna(), b['number'].fillna(0).astype('int64').astype(str), b['name'].astype(str))
    pos = {k: i for i, k in enumerate(qkey)}
    split = np.array(D['split'])
    F = F[F.index.isin(pos.keys())].copy()
    F['i'] = [pos[k] for k in F.index]; F['split'] = split[F.i]
    F['logp'] = 2 * (LOG_C - D['H'].numpy()[F.i] / 5 - D['logD'].numpy()[F.i])
    tv = F[F.split.isin(['neo_train', 'neo_val']) & (F.n >= 15) & (F.beta_err < 0.004)]
    r, pv = pearsonr(tv.beta, tv.logp)
    print(f'train+val fits with n>=15 and slope error <0.004: {len(tv)}; r(slope, log p) = {r:.2f} (p={pv:.1e})')

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = 10 ** tv.logp
    ax[0].errorbar(x, tv.beta, yerr=tv.beta_err, fmt='o', ms=2.5, lw=0.5, color='#3B6EA8', alpha=0.6, mew=0)
    bins = np.quantile(tv.logp, np.linspace(0, 1, 8))
    cen = [np.median(tv.beta[(tv.logp >= lo) & (tv.logp <= hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
    ax[0].plot(10 ** (0.5 * (bins[:-1] + bins[1:])), cen, '-', color='#C0504D', lw=1.6, label='Running median')
    ax[0].set_xscale('log'); ax[0].set_xticks([0.02, 0.05, 0.1, 0.2, 0.5]); ax[0].set_xticklabels(['0.02', '0.05', '0.1', '0.2', '0.5']); ax[0].minorticks_off(); ax[0].set_xlabel('Infrared geometric albedo'); ax[0].set_ylabel('Phase slope β (mag/deg)')
    ax[0].set_title(f'a  Training and validation NEOs (n = {len(tv)}, r = {r:.2f})', fontsize=8, loc='left')
    ax[0].set_ylim(0, 0.07); ax[0].legend(fontsize=7, frameon=False)

    q, nm = a.obj
    df = pd.concat([pd.read_parquet(f) for d in a.fink for f in sorted(glob.glob(os.path.join(d, 'part_*.parquet')))],
                   ignore_index=True)
    df['query'] = df['query'].astype(str); g = df[df['query'] == q].copy()
    for c in ['fid', 'phase', 'reduced_mag', 'mag_err']:
        g[c] = pd.to_numeric(g[c], errors='coerce')
    g = g.dropna(subset=['reduced_mag', 'phase', 'fid', 'mag_err']); g = g[g.fid.isin([1, 2])]
    gr = pd.read_csv(a.pairs, dtype={'qkey': str}).set_index('qkey')['gr_ztf0'].get(q, 0.55)
    m = np.where(g.fid == 1, g.reduced_mag - gr, g.reduced_mag)
    f = F.loc[q]
    for fid, col, lab in [(1, '#4C9A55', f'g − {gr:.2f}'), (2, '#C0504D', 'r')]:
        s = g.fid.to_numpy() == fid
        ax[1].errorbar(g.phase[s], m[s], yerr=g.mag_err[s], fmt='o', ms=3, lw=0.6, color=col, label=lab)
    ph = np.linspace(0, g.phase.max() + 3, 50)
    ax[1].plot(ph, f.Hz + f.beta * ph, 'k-', lw=1)
    ax[1].errorbar([0], [f.Hz], yerr=[f.Hz_err], fmt='s', ms=4, color='k', mfc='white', label='Intercept $H_z$')
    ax[1].invert_yaxis(); ax[1].set_xlabel('Phase angle (deg)'); ax[1].set_ylabel('Reduced magnitude (r)')
    ax[1].set_title(f'b  {nm}: β = {f.beta:.4f} ± {f.beta_err:.4f} mag/deg', fontsize=8, loc='left')
    ax[1].legend(fontsize=7, frameon=False, loc='upper right')
    fig.tight_layout(); fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out, f'| {nm}: n={int(f.n)} Hz={f.Hz:.2f}±{f.Hz_err:.2f} catalogue H={D["H"].numpy()[int(f.i)]:.2f}')


if __name__ == '__main__':
    main()
