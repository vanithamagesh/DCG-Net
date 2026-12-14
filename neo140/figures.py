"""Make every manuscript figure and table from the saved experiment outputs.

Usage:
  python figures.py --scratch SCRATCH --bft ssoBFT.parquet --out manuscript

SCRATCH must hold out/dataset.pt, out/dataset_pair.pt, out/test_flags.csv,
out/ztf_pairs.csv, out/results_r1.json, out/results_ztf_ref.json,
out/results_pair.json and the run folders runs, runs2, runs3, runs4.
Writes PNG figures to OUT/figures and Markdown tables to OUT/tables.md.
"""
import argparse, glob, json, math, os, sys
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as EV
from model import NEO140, LOG_C, LOG140

# Okabe-Ito
C = dict(black='#000000', orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442',
         blue='#0072B2', red='#D55E00', purple='#CC79A7', grey='#999999')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'figure.dpi': 100, 'axes.titlesize': 9.5, 'legend.frameon': False})
NAMES = {'fixed_0.14': 'Fixed albedo 0.14', 'pop_mixture': 'Population mixture',
         'avgcol_gbm': 'Averaged colours + GBM', 'orbit_only': 'Orbit prior only',
         'catonly_full': 'NEO-140, catalogue colours', 'ztf_full': 'NEO-140, + raw ZTF',
         'pair_full': 'NEO-140, + ZTF pair colour', 'phys_beta': 'NEO-140, + phase slope', 'phys_hz': 'NEO-140, + H fusion',
         'phys_full': 'NEO-140, + ZTF phase-curve physics', 'full': 'NEO-140 (full)',
         'single_gauss': 'Single Gaussian', 'no_hnoise': 'No H-noise term', 'no_pretrain': 'No pretraining'}


def load_preds(D, te, run_dirs):
    preds = {}
    for f in sorted(f for r in run_dirs for f in glob.glob(os.path.join(r, '*_s*.npy'))):
        cfg = os.path.basename(f).rsplit('_s', 1)[0]
        r = np.load(f, allow_pickle=True).item()['neo_test']
        assert (r['idx'] == te).all()
        preds.setdefault(cfg, []).append(r)
    out = {}
    for k, v in preds.items():
        n = len(v)
        out[k] = dict(p140=np.mean([r['p140'] for r in v], 0), logD_mean=np.mean([r['logD_mean'] for r in v], 0),
                      lw=np.concatenate([r['lw'] - np.log(n) for r in v], 1),
                      muD=np.concatenate([r['muD'] for r in v], 1), sD=np.concatenate([r['sD'] for r in v], 1))
    return out


def save(fig, out, name):
    fig.savefig(os.path.join(out, 'figures', name), bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1
def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec='#333333', lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=7, linespacing=1.15)
    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.9, color='#333333'))
    box(1, 31, 18, 11, 'Orbit elements,\nH, dynamical\nclass', '#E8F1FA')
    box(1, 3, 18, 20, 'Colour tokens\n(any number,\nany survey):\nvalue, error,\nindex, survey,\nphase', '#FDF0DC')
    box(24, 31, 16, 11, 'Orbit MLP', '#E8F1FA')
    box(24, 3, 16, 20, 'Set\ntransformer\n2 layers,\n4 heads,\nattention\npooling', '#FDF0DC')
    box(45, 31, 16, 11, 'Prior over\nlog10 albedo\n(K = 3)', '#E8F1FA')
    box(45, 3, 16, 20, 'Colour\nlikelihood\nover log10\nalbedo\n(M = 2)', '#FDF0DC')
    box(66, 17, 13, 13, 'Bayesian\nproduct\n(K × M\nGaussians)', '#E6F4EA')
    box(84, 29, 15, 14, 'Physics\nlayer:\nD from H, p\n+ H noise', '#F3E6F0')
    box(84, 3, 15, 15, 'Outputs:\nD mixture,\nP(D > 140 m)', '#EEEEEE')
    arrow(19.6, 36.5, 23.4, 36.5); arrow(19.6, 13, 23.4, 13); arrow(40.6, 36.5, 44.4, 36.5); arrow(40.6, 13, 44.4, 13)
    arrow(32, 30.4, 45, 23.6)          # orbit context into likelihood
    arrow(61.6, 36.5, 66, 30.6); arrow(61.6, 13, 66, 16.4); arrow(79.6, 25, 83.6, 31); arrow(91.5, 28.4, 91.5, 18.6)
    ax.text(36.5, 25.8, 'context', fontsize=6.2, color='#555555', rotation=-27)
    ax.text(72.5, 11.5, 'no colours:\nprior only', fontsize=6.2, color='#555555', ha='center')
    save(fig, out, 'fig1_architecture.png')


# ---------------------------------------------------------------- Fig 2
def fig_data(out, D, exclude=()):
    # labels rounded to 1 cm so that objects labelled exactly 70 or 140 m fall in the bin their label implies
    split = np.array(D['split']); Dm = np.round(10 ** D['logD'].numpy().astype(np.float64), 2)
    ncat = D['n_cat'].numpy(); npair = D['n_pair'].numpy()
    neo = np.isin(split, ['neo_train', 'neo_val', 'neo_test']) & ~np.isin(np.array(D['name']), list(exclude))
    nw = neo & np.isin(split, ['neo_train', 'neo_val']); nt = neo & (split == 'neo_test')
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    bins = np.logspace(1, 4.5, 36)
    # (a) filled NEOWISE histogram, test set as an outline on top, so neither hides the other
    ax[0].hist(Dm[nw], bins, color=C['sky'], alpha=0.55, lw=0,
               label=f'NEOWISE (train + val), n = {nw.sum():,}')
    ax[0].hist(Dm[nt], bins, histtype='step', color=C['red'], lw=1.4,
               label=f'Spitzer/other (test), n = {nt.sum():,}')
    top = ax[0].get_ylim()[1]; ax[0].set_ylim(0, top * 1.45)          # headroom for the legend
    ax[0].axvline(140, color=C['black'], ls='--', lw=0.9)
    ax[0].text(128, top * 1.36, '140 m', fontsize=7, ha='right', va='center')
    ax[0].set_xscale('log'); ax[0].set_xlabel('Infrared diameter (m)'); ax[0].set_ylabel('NEOs')
    ax[0].legend(fontsize=7, loc='upper right', handlelength=1.4, borderaxespad=0.2)
    ax[0].set_title('a  Labelled near-Earth objects')
    edges = np.array([10, 70, 140, 280, 500, 1000, 3000, 40000]); mid = np.sqrt(edges[:-1] * edges[1:])
    fc, fp, nn = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = neo & (Dm >= lo) & (Dm < hi); nn.append(s.sum())
        fc.append((ncat[s] > 0).mean()); fp.append(((ncat[s] > 0) | (npair[s] > 0)).mean())
    ax[1].axvline(140, color=C['black'], ls='--', lw=0.9, zorder=1)
    ax[1].plot(mid, fc, 'o-', color=C['grey'], label='catalogue colours', zorder=2)
    ax[1].plot(mid, fp, 's-', color=C['green'], label='catalogue or ZTF pair colour', zorder=3)
    for x, y, n in zip(mid, fp, nn):   # counts to the upper left of each point, on a white patch
        ax[1].annotate(f'{n}', (x, y), xytext=(-5, 6), textcoords='offset points', ha='right', va='bottom',
                       fontsize=6.5, color='#444444', zorder=4,
                       bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
    ax[1].set_xscale('log'); ax[1].set_ylim(0, 1); ax[1].set_xlim(15, 25000); ax[1].set_xlabel('Infrared diameter (m)')
    ax[1].set_ylabel('Fraction with photometry'); ax[1].legend(fontsize=7, loc='lower right')
    ax[1].set_title('b  Colour coverage (numbers: NEOs per bin)')
    fig.tight_layout(w_pad=2.0)
    save(fig, out, 'fig2_data.png')


# ---------------------------------------------------------------- Fig 3
def fig_ztf(out, pairs_csv, bft):
    import pyarrow.parquet as pq
    L = lambda x: list(x) if x is not None else []
    O = pd.read_csv(pairs_csv, dtype={'qkey': str})
    t = pq.read_table(bft, columns=['id', 'number', 'colors.index', 'colors.color.value', 'colors.color.error.max',
                                    'colors.facility', 'taxonomy.complex', 'albedo.value']).to_pandas()
    t['qkey'] = np.where(t['number'].notna(), t['number'].fillna(0).astype('int64').astype(str), t['id'].str.replace('_', ' '))
    t = t[t.qkey.isin(set(O.qkey))].set_index('qkey')
    def sd(r):
        v = [(x, abs(e)) for i, x, e, f in zip(L(r['colors.index']), L(r['colors.color.value']),
                                                L(r['colors.color.error.max']), L(r['colors.facility']))
             if i == 'g-r' and f == 'SDSS' and x is not None and e is not None]
        return min(v, key=lambda z: z[1]) if v else (np.nan, np.nan)
    s = pd.DataFrame([sd(r) for _, r in t.iterrows()], index=t.index, columns=['sdss', 'sdss_err'])
    O = O.join(s, on='qkey').join(t[['taxonomy.complex', 'albedo.value']], on='qkey')
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    g = O[(O.sdss_err < 0.05) & (O.gr_err < 0.03)]
    r = np.corrcoef(g.gr_ztf0, g.sdss)[0, 1]
    ax[0].errorbar(g.gr_ztf0, g.sdss, xerr=g.gr_err / 0.766, yerr=g.sdss_err, fmt='o', ms=3, color=C['blue'],
                   ecolor='#9bbbd8', elinewidth=0.6, label=f'n = {len(g)}, r = {r:.2f}')
    xx = np.linspace(0.2, 1.0, 10)
    ax[0].plot(xx, 0.141 + 0.766 * xx, color=C['red'], lw=1, label='calibration (31 most precise)')
    ax[0].set_xlabel('ZTF same-night g − r at phase 0 (mag)'); ax[0].set_ylabel('SDSS g − r (mag)')
    ax[0].legend(fontsize=7); ax[0].set_title('a  ZTF pair colour vs SDSS')
    a = O.dropna(subset=['albedo.value']); a = a[a.gr_err < 0.03]
    grp = a['taxonomy.complex'].map(lambda c: 'S, Q, V, L, K' if c in ('S', 'Q', 'V', 'L', 'K', 'A', 'R')
                                    else 'C, B, Ch, D, P' if c in ('C', 'B', 'Ch', 'D', 'P', 'Cb', 'T')
                                    else 'X, M, E' if c in ('X', 'M', 'E') else 'unclassified')
    for k, col in [('unclassified', C['grey']), ('S, Q, V, L, K', C['orange']), ('C, B, Ch, D, P', C['blue']), ('X, M, E', C['purple'])]:
        m = grp == k
        ax[1].scatter(a.gr_sdss[m], a['albedo.value'][m], s=7 if k == 'unclassified' else 12, color=col,
                      alpha=0.5 if k == 'unclassified' else 0.85, label=f'{k} ({m.sum()})', lw=0)
    ra = np.corrcoef(a.gr_sdss, np.log10(a['albedo.value']))[0, 1]
    ax[1].set_yscale('log'); ax[1].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5]); ax[1].set_yticklabels(['0.02', '0.05', '0.1', '0.2', '0.5']); ax[1].minorticks_off(); ax[1].set_xlabel('ZTF pair colour on SDSS scale (mag)'); ax[1].set_ylabel('Infrared albedo')
    ax[1].legend(fontsize=6.5, loc='lower right'); ax[1].set_title(f'b  Colour vs albedo (n = {len(a)}, r = {ra:.2f})')
    save(fig, out, 'fig3_ztf_colours.png')
    return dict(n_precise=len(g), r_sdss=r, n_alb=len(a), r_alb=ra)


# ---------------------------------------------------------------- Fig 4
def fig_scatter(out, D, te, keep, base, preds):
    logD = D['logD'].numpy()[te]; ntok = D['ntok'].numpy()[te]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for a_, (k, p) in zip(ax, [('fixed_0.14', base['fixed_0.14']), ('pair_full', preds['pair_full'])]):
        x = 10 ** logD[keep]; y = 10 ** p['logD_mean'][keep]; has = ntok[keep] > 0
        a_.scatter(x[~has], y[~has], s=6, color=C['grey'], alpha=0.6, lw=0, label='no photometry')
        a_.scatter(x[has], y[has], s=7, color=C['blue'], alpha=0.7, lw=0, label='with colours')
        lim = [20, 3e4]; a_.plot(lim, lim, color='k', lw=0.7)
        a_.axvline(140, color=C['red'], ls='--', lw=0.8, label='140 m'); a_.axhline(140, color=C['red'], ls='--', lw=0.8)
        rm = np.sqrt(np.mean((p['logD_mean'][keep] - logD[keep]) ** 2))
        a_.set_xscale('log'); a_.set_yscale('log'); a_.set_xlim(lim); a_.set_ylim(lim)
        a_.set_xlabel('Infrared diameter (m)'); a_.set_title(f'{"ab"[k == "pair_full"]}  {NAMES[k]}  (RMSE {rm:.3f} dex)')
    ax[0].set_ylabel('Predicted diameter (m)'); ax[0].legend(fontsize=7, loc='upper left')
    save(fig, out, 'fig4_pred_vs_ir.png')


# ---------------------------------------------------------------- Fig 5, 6
def forest(ax, rows, title):
    y = np.arange(len(rows))[::-1]
    for yi, (lab, ci, col) in zip(y, rows):
        if ci is None or any(np.isnan(ci)):
            continue
        ax.plot([ci[0], ci[2]], [yi, yi], color=col, lw=1.6); ax.plot(ci[1], yi, 'o', color=col, ms=4)
    ax.axvline(0, color='k', lw=0.7); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_title(title); ax.set_xlabel('NLL improvement (nats per object)')


def fig_forest(out, Rpair, R1, Rztf):
    subs = [('all_test', 'all test (882)'), ('window_70_280m', '70–280 m (178)'), ('with_colours', 'with photometry (417)'),
            ('with_ztf_pair', 'with ZTF pair colour (197)')]
    cols = [C['black'], C['red'], C['blue'], C['green']]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.2))
    rows = []
    for other in ['fixed_0.14', 'pop_mixture', 'avgcol_gbm', 'orbit_only', 'catonly_full']:
        for (s, sl), col in zip(subs, cols):
            ci = Rpair['bootstrap_vs_full'].get(f'pair_full_vs_{other}:{s}', {}).get('nll_gain')
            rows.append((f'vs {NAMES[other]} · {sl}', ci, col))
    forest(ax[0], rows, 'a  NEO-140 (+ ZTF pair colour) against baselines')
    rows = []
    for other in ['single_gauss', 'no_hnoise', 'no_pretrain', 'orbit_only']:
        for (s, sl), col in zip(subs[:3], cols[:3]):
            sl = sl.replace('417', '336')
            ci = R1['bootstrap_vs_full'].get(f'full_vs_{other}:{s}', {}).get('nll_gain')
            rows.append((f'{NAMES[other]} · {sl}', ci, col))
    for (s, sl), col in zip(subs[:2], cols[:2]):
        ci = Rztf['bootstrap_vs_full'].get(f'ztf_full_vs_catonly_full:{s}', {}).get('nll_gain')
        rows.append((f'raw ZTF tokens vs catalogue · {sl}', ci, col))
        ci = Rpair['bootstrap_vs_full'].get(f'pair_full_vs_catonly_full:{s}', {}).get('nll_gain')
        rows.append((f'ZTF pair colour vs catalogue · {sl}', ci, col))
    forest(ax[1], rows, 'b  Ablations and ZTF variants')
    fig.tight_layout(); save(fig, out, 'fig5_forest.png')


# ---------------------------------------------------------------- Fig 6 reliability
def fig_reliability(out, D, te, keep, base, preds):
    logD = D['logD'].numpy()[te]; s = D['s_logD'].numpy()[te]; Dm = 10 ** logD
    ysoft = norm.sf(LOG140, logD, s)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for a_, (sub, title) in zip(ax, [(keep, 'a  All test NEOs (882)'), (keep & (Dm >= 70) & (Dm <= 280), 'b  70–280 m (178)')]):
        for k, col, mk in [('fixed_0.14', C['grey'], 's'), ('catonly_full', C['blue'], 'o'), ('pair_full', C['green'], '^')]:
            p = (base.get(k) or preds[k])['p140'][sub]; y = ysoft[sub]
            b = np.clip((p * 5).astype(int), 0, 4)
            xs = [p[b == i].mean() for i in range(5) if (b == i).sum() >= 5]
            ys = [y[b == i].mean() for i in range(5) if (b == i).sum() >= 5]
            a_.plot(xs, ys, mk + '-', color=col, ms=4, lw=1, label=NAMES[k])
        a_.plot([0, 1], [0, 1], color='k', lw=0.6, ls=':'); a_.set_xlim(0, 1); a_.set_ylim(0, 1)
        a_.set_xlabel('Predicted P(D > 140 m)'); a_.set_title(title)
    ax[0].set_ylabel('Mean P(D_IR > 140 m)'); ax[1].legend(fontsize=7, loc='upper left')
    save(fig, out, 'fig6_reliability.png')


# ---------------------------------------------------------------- Fig 7 worked examples
def fig_examples(out, D, te, keep, scratch):
    model = NEO140(D['orb'].shape[1], D['vocab_sizes'])
    model.load_state_dict(torch.load(os.path.join(scratch, 'runs4', 'pair_full_s0.pt'), weights_only=True)); model.eval()
    names = np.array(D['name'])
    npair = D['n_pair'].numpy(); ntok = D['ntok'].numpy(); Dm = 10 ** D['logD'].numpy()
    cand = te[keep[np.arange(len(te))] & (npair[te] > 0) & (Dm[te] > 60) & (Dm[te] < 400)]
    b = {k: D[k][cand] for k in ['tok_num', 'tok_cat', 'mask', 'orb', 'H', 'Herr', 'logD', 's_logD', 'is_neo']}
    with torch.no_grad():
        lw, mu, sd = model.diameter_mixture(b)
        lw0, m0, s0 = model.prior(model.orb(b['orb']))
        hsys = model.log_hsys.exp()[1]; sH = torch.sqrt(b['Herr'] ** 2 + hsys ** 2)
        mu0 = LOG_C - 0.5 * m0 - b['H'][:, None] / 5; sd0 = torch.sqrt((0.5 * s0) ** 2 + (0.2 * sH[:, None]) ** 2)
    def mean(l, m): return (l.exp() * m).sum(1).numpy()
    err_post = np.abs(mean(lw, mu) - b['logD'].numpy()); err_prior = np.abs(mean(lw0, mu0) - b['logD'].numpy())
    gain = err_prior - err_post
    pick = [int(np.argmax(gain)), int(np.argmin(gain))]
    wp = np.flatnonzero(names == '2000_WP19')
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=False)
    grid = np.linspace(1.0, 3.6, 600)
    def dens(l, m, s): return (l.exp()[:, None] * torch.exp(-0.5 * ((torch.tensor(grid)[None] - m[:, None]) / s[:, None]) ** 2)
                               / (s[:, None] * math.sqrt(2 * math.pi))).sum(0).numpy()
    titles = ['a  Largest improvement', 'b  Largest degradation', 'c  No colours']
    rows = []
    for j, i in enumerate(pick):
        a_ = ax[j]
        a_.plot(10 ** grid, dens(lw0[i], mu0[i], sd0[i]), color=C['grey'], lw=1.2, label='orbit prior')
        a_.plot(10 ** grid, dens(lw[i], mu[i], sd[i]), color=C['green'], lw=1.4, label='posterior with colours')
        rows.append((names[cand[i]], Dm[cand[i]]))
    if len(wp):
        k = int(wp[0]); bb = {kk: D[kk][[k]] for kk in b}
        with torch.no_grad():
            l2, m2, s2 = model.diameter_mixture(bb)
        ax[2].plot(10 ** grid, dens(l2[0], m2[0], s2[0]), color=C['grey'], lw=1.2, label='orbit prior (= posterior)')
        rows.append(('2000_WP19', Dm[k]))
        Hk = float(D['H'][k]); ax[2].axvline(10 ** (LOG_C - 0.5 * math.log10(0.14) - Hk / 5), color=C['orange'], lw=1, ls='-.',
                                             label='fixed albedo 0.14')
    for a_, (nm, d), t in zip(ax, rows, titles):
        a_.axvline(d, color='k', lw=1, label='infrared diameter'); a_.axvline(140, color=C['red'], ls='--', lw=0.8, label='140 m')
        a_.set_xscale('log'); a_.set_xlim(20, 2000); a_.set_yticks([]); a_.set_xlabel('Diameter (m)')
        a_.set_title(f'{t}\n{nm.replace("_", " ")}', fontsize=8)
    ax[0].legend(fontsize=6.3, loc='upper right'); ax[2].legend(fontsize=6.3, loc='upper right')
    fig.tight_layout(); save(fig, out, 'fig7_examples.png')
    return rows


# ---------------------------------------------------------------- tables
def md_table(df):
    cols = list(df.columns)
    s = '| ' + ' | '.join(cols) + ' |\n|' + '|'.join(['---'] * len(cols)) + '|\n'
    for _, r in df.iterrows():
        s += '| ' + ' | '.join(str(r[c]) for c in cols) + ' |\n'
    return s


def tables(out, Rpair, R1, Rztf, Rphys=None, Rmb=None, Rscore=None):
    T = []
    keys = ['fixed_0.14', 'pop_mixture', 'avgcol_gbm', 'orbit_only', 'catonly_full', 'pair_full']
    for sub, lab in [('all_test', 'All test NEOs (n = 882)'), ('window_70_280m', '70–280 m (n = 178)'),
                     ('with_colours', 'With photometry (n = 417)'), ('with_ztf_pair', 'With ZTF pair colour (n = 197)')]:
        rows = []
        for k in keys + ['ztf_full']:
            src = Rztf if k == 'ztf_full' else Rpair
            m = src['metrics'][k][sub] if k in src['metrics'] and sub in src['metrics'][k] else None
            if m is None:
                continue
            rows.append({'Model': NAMES[k], 'NLL': f"{m['nll']:.3f}", 'RMSE (dex)': f"{m['rmse_logD']:.3f}",
                         'Median |ΔD|/D': f"{100*m['median_frac_err']:.0f}%", 'AUC': f"{m.get('auc', float('nan')):.3f}",
                         'Recall @ FPR 10%': f"{m.get('recall_at_fpr10', float('nan')):.3f}",
                         'Brier': f"{m['brier_soft']:.3f}", 'ECE': f"{m['ece_soft']:.3f}"})
        T.append(f'### {lab}\n\n' + md_table(pd.DataFrame(rows)))
    def ci(c): return f'{c[1]:+.3f} [{c[0]:+.3f}, {c[2]:+.3f}]' if c and not any(np.isnan(c)) else '—'
    def ci100(c): return f'{c[1]:+.1f} [{c[0]:+.1f}, {c[2]:+.1f}]' if c else '—'
    rows = []
    for other in ['fixed_0.14', 'pop_mixture', 'avgcol_gbm', 'orbit_only', 'catonly_full']:
        for sub in ['all_test', 'window_70_280m', 'with_colours', 'with_ztf_pair', 'window_with_ztf_pair']:
            c = Rpair['bootstrap_vs_full'].get(f'pair_full_vs_{other}:{sub}')
            if c:
                rows.append({'Comparison': f'vs {NAMES[other]}', 'Subset': sub, 'ΔNLL': ci(c['nll_gain']),
                             'ΔRecall per 100': ci100(c['recall_gain_per100']), 'ΔAUC': ci(c['auc_gain'])})
    T.append('### Bootstrap differences, NEO-140 + ZTF pair colour minus comparison\n\n' + md_table(pd.DataFrame(rows)))
    rows = []
    for other in ['single_gauss', 'no_hnoise', 'no_pretrain', 'orbit_only']:
        for sub in ['all_test', 'window_70_280m', 'with_colours', 'spitzer_verified']:
            c = R1['bootstrap_vs_full'].get(f'full_vs_{other}:{sub}')
            if c:
                rows.append({'Ablation (removed)': NAMES[other], 'Subset': sub, 'ΔNLL': ci(c['nll_gain']),
                             'ΔRecall per 100': ci100(c['recall_gain_per100']), 'ΔAUC': ci(c['auc_gain'])})
    T.append('### Ablations (round 1, catalogue colours), full minus ablated\n\n' + md_table(pd.DataFrame(rows)))
    rows = []
    for sub in ['all_test', 'window_70_280m', 'with_colours', 'window_with_colours']:
        c = Rztf['bootstrap_vs_full'].get(f'ztf_full_vs_catonly_full:{sub}')
        d = Rpair['bootstrap_vs_full'].get(f'pair_full_vs_catonly_full:{sub}')
        rows.append({'Subset': sub, 'Raw ZTF tokens − catalogue': ci(c['nll_gain']) if c else '—',
                     'ZTF pair colour − catalogue': ci(d['nll_gain']) if d else '—'})
    T.append('### ZTF input variants (ΔNLL, positive = variant better)\n\n' + md_table(pd.DataFrame(rows)))
    if Rphys is not None:
        rows = []
        for k in ['pair_full', 'phys_beta', 'phys_hz', 'phys_full']:
            for sub in ['all_test', 'window_70_280m', 'with_colours', 'with_ztf_phys', 'window_with_ztf_phys', 'spitzer_verified']:
                m = Rphys['metrics'].get(k, {}).get(sub)
                if m:
                    rows.append({'Model': NAMES.get(k, k), 'Subset': f"{sub} (n = {m['n']})", 'NLL': f"{m['nll']:.3f}",
                                 'RMSE (dex)': f"{m['rmse_logD']:.3f}", 'Median |ΔD|/D': f"{100*m['median_frac_err']:.0f}%",
                                 'AUC': f"{m['auc']:.3f}", 'Recall @ FPR 10%': f"{m['recall_at_fpr10']:.3f}",
                                 'Brier': f"{m['brier_soft']:.3f}", 'ECE': f"{m['ece_soft']:.3f}"})
        T.append('### ZTF phase-curve configurations\n\n' + md_table(pd.DataFrame(rows)))
        rows = []
        for other in ['fixed_0.14', 'pop_mixture', 'avgcol_gbm', 'orbit_only', 'catonly_full', 'pair_full', 'phys_beta', 'phys_hz']:
            for sub in ['all_test', 'window_70_280m', 'with_colours', 'with_ztf_pair', 'window_with_ztf_pair', 'spitzer_verified']:
                c = Rphys['bootstrap_vs_full'].get(f'phys_full_vs_{other}:{sub}')
                if c and c.get('nll_gain') and not any(np.isnan(c['nll_gain'])):
                    rows.append({'Comparison': f'vs {NAMES.get(other, other)}', 'Subset': sub, 'ΔNLL': ci(c['nll_gain']),
                                 'ΔRecall per 100': ci100(c['recall_gain_per100']), 'ΔAUC': ci(c['auc_gain'])})
        T.append('### Bootstrap differences, NEO-140 + ZTF phase-curve physics minus comparison\n\n' + md_table(pd.DataFrame(rows)))
    if Rmb is not None:
        rows = []
        for r in Rmb['table']:
            rows.append({'Model': r['model'], 'Log-albedo MAE': f"{r['mae_all']:.3f}",
                         'Reduction': f"{100*r['red_all']:.1f}% [{100*r['red_ci'][0]:.1f}, {100*r['red_ci'][1]:.1f}]",
                         'D < 5 km': f"{100*r['red_D < 5 km']:.1f}%", 'D ≥ 5 km': f"{100*r['red_D >= 5 km']:.1f}%",
                         'RMSE log D': f"{r['rmse_logD']:.3f}", 'NLL': f"{r['nll_D']:.3f}" if 'nll_D' in r else '—'})
        ins = Rmb['insample_murray']
        T.append(f"### Main-belt comparison with Murray (2023): {Rmb['n_train']} training, {Rmb['n_test']} held-out asteroids\n\n"
                 + md_table(pd.DataFrame(rows)) + f"\nIn-sample (Murray protocol): mean MAE {ins['mae_mean']:.3f}, "
                 f"Murray {ins['mae_murray']:.3f}, reduction {100*(1-ins['mae_murray']/ins['mae_mean']):.1f}%.\n")
        rows = [{'Model': k, 'ΔMAE vs Murray': ci(v['mae_gain']), 'ΔNLL vs Murray': ci(v['nll_gain'])} for k, v in Rmb['vs_murray'].items()]
        T.append('### Main belt: paired bootstrap against the Murray re-implementation (positive = better)\n\n' + md_table(pd.DataFrame(rows)))
    if Rscore is not None:
        rows = []
        for k, r in Rscore['A (label-convolved, Eq. 11)'].items():
            rb = Rscore['B (not convolved)'][k]; dec = Rscore.get('decision', {}).get(k, {})
            g = lambda rr: ci(rr['gain_vs_ref_all']) if 'gain_vs_ref_all' in rr else '(reference)'
            rows.append({'Model': k, 'NLL all (Eq. 11)': f"{r['all']:.3f}", 'NLL 70–280 m': f"{r['window']:.3f}",
                         'NLL with fit': f"{r['with fit']:.3f}", 'Gain (Eq. 11)': g(r), 'Gain (no convolution)': g(rb),
                         'Cov68 (Eq. 11 / none)': f"{r['cov68']:.2f} / {rb['cov68']:.2f}",
                         'Window AUC': f"{dec.get('window', {}).get('auc', float('nan')):.3f}",
                         'Window recall': f"{dec.get('window', {}).get('recall_at_fpr10', float('nan')):.3f}"})
        T.append('### TabPFN v2 and scoring rules (gain relative to NEO-140 + ZTF phase-curve physics)\n\n' + md_table(pd.DataFrame(rows)))
    open(os.path.join(out, 'tables.md'), 'w').write('\n\n'.join(T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scratch', required=True); ap.add_argument('--bft', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); S = a.scratch
    os.makedirs(os.path.join(a.out, 'figures'), exist_ok=True)
    D = torch.load(os.path.join(S, 'out', 'dataset_pair.pt'), weights_only=False)
    split = np.array(D['split'])
    ix = {s: np.flatnonzero(split == s) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
    te = ix['neo_test']
    fl = pd.read_csv(os.path.join(S, 'out', 'test_flags.csv')).set_index('name')
    keep = ~fl['exclude'].reindex(pd.Index(np.array(D['name'])[te])).fillna(False).to_numpy(bool)
    base = {k: f(te) for k, f in EV.baselines(D, ix).items()}
    preds = load_preds(D, te, [os.path.join(S, r) for r in ['runs2', 'runs4']])
    Rpair = json.load(open(os.path.join(S, 'out', 'results_pair.json')))
    R1 = json.load(open(os.path.join(S, 'out', 'results_r1.json')))
    Rztf = json.load(open(os.path.join(S, 'out', 'results_ztf_ref.json')))
    fig_architecture(a.out); fig_data(a.out, D, exclude=fl.index[fl['exclude'].fillna(False).astype(bool)])
    st = fig_ztf(a.out, os.path.join(S, 'out', 'ztf_pairs.csv'), a.bft)
    fig_scatter(a.out, D, te, keep, base, preds); fig_forest(a.out, Rpair, R1, Rztf)
    fig_reliability(a.out, D, te, keep, base, preds)
    ex = fig_examples(a.out, D, te, keep, S)
    def opt(*p):
        f = os.path.join(S, *p)
        return json.load(open(f)) if os.path.exists(f) else None
    tables(a.out, Rpair, R1, Rztf, opt('out', 'results_phys.json'), opt('mb', 'mb_results.json'),
           opt('out', 'scoring_rules.json'))
    print('ztf stats', st); print('examples', ex)


if __name__ == '__main__':
    main()
