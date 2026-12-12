"""Build the training/evaluation tensors for the NEO-140 model.

Inputs
  --bft   SsODNet best-values table (ssoBFT-latest_Asteroid.parquet)
  --jpl   JPL SBDB query result (JSON) listing NEOs with NEOWISE diameters
Output
  --out   a torch .pt file with padded colour-token sets, orbit features,
          absolute magnitudes, infrared labels and split assignments.

Splits (by object, never shared):
  pretrain : non-NEO asteroids with an infrared diameter + albedo (mostly NEOWISE)
  neo_train/neo_val : NEOs whose diameter is the NEOWISE PDS value (JPL)
  neo_test : NEOs with a diameter in SsODNet but none at JPL
             (mostly Spitzer; also radar and other sources)
"""
import argparse, json
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch

MAXTOK = 32
LN10 = np.log(10.0)

def L(x):
    return list(x) if x is not None else []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bft', required=True)
    ap.add_argument('--jpl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-pretrain', type=int, default=0, help='subsample pretrain set (0 = all)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    oe = 'orbital_elements.'
    cols = ['id', 'number', 'class',
            'absolute_magnitude.H.value', 'absolute_magnitude.H.error.max',
            'diameter.value', 'diameter.error.min', 'diameter.error.max',
            'albedo.value', 'albedo.error.min', 'albedo.error.max',
            oe+'semi_major_axis.value', oe+'eccentricity.value', oe+'inclination.value',
            'tisserand_parameters.Jupiter.value',
            'colors.index', 'colors.color.value', 'colors.color.error.min', 'colors.color.error.max',
            'colors.phot_sys', 'colors.technique', 'colors.facility']
    df = pq.read_table(a.bft, columns=cols).to_pandas()
    df = df.rename(columns={'absolute_magnitude.H.value': 'H', 'absolute_magnitude.H.error.max': 'Herr',
                            oe+'semi_major_axis.value': 'a', oe+'eccentricity.value': 'e',
                            oe+'inclination.value': 'i', 'tisserand_parameters.Jupiter.value': 'TJ'})
    df['is_neo'] = df['class'].astype(str).str.startswith('NEA')

    # ---- labels -------------------------------------------------------
    D = df['diameter.value'] * 1000.0                     # metres
    sD = 0.5 * (df['diameter.error.max'] - df['diameter.error.min']) * 1000.0
    df['D_lab'] = D
    df['sD_lab'] = sD

    # JPL / NEOWISE labels override for NEOs
    j = json.load(open(a.jpl))
    jp = pd.DataFrame(j['data'], columns=j['fields'])
    for c in ['diameter', 'diameter_sigma', 'albedo', 'H']:
        jp[c] = pd.to_numeric(jp[c], errors='coerce')
    df['key'] = np.where(df['number'].notna(), df['number'].fillna(0).astype('int64').astype(str),
                         df['id'].astype(str).str.replace('_', ' '))
    jp = jp.rename(columns={'pdes': 'key'})[['key', 'diameter', 'diameter_sigma']]
    df = df.merge(jp, on='key', how='left')
    neow = df['is_neo'] & df['diameter'].notna()
    df.loc[neow, 'D_lab'] = df.loc[neow, 'diameter'] * 1000.0
    df.loc[neow, 'sD_lab'] = df.loc[neow, 'diameter_sigma'] * 1000.0
    df['src'] = np.where(neow, 'NEOWISE', np.where(df['D_lab'].notna(), 'other', 'none'))

    ok = df['D_lab'].notna() & (df['D_lab'] > 0) & df['H'].notna() & df['a'].notna()
    df = df[ok].copy()
    # fractional diameter error -> sigma in log10 D; floor at 10% (thermal-model systematics)
    frac = (df['sD_lab'] / df['D_lab']).where(lambda x: x > 0)
    frac = frac.fillna(frac.median()).clip(lower=0.10)
    df['logD'] = np.log10(df['D_lab'])
    df['s_logD'] = frac / LN10
    df['Herr'] = df['Herr'].fillna(0.3).clip(lower=0.05)

    # ---- splits ------------------------------------------------------
    split = np.full(len(df), '', dtype=object)
    split[(~df['is_neo']).to_numpy()] = 'pretrain'
    nw = (df['is_neo'] & (df['src'] == 'NEOWISE')).to_numpy()
    r = rng.random(len(df))
    split[nw & (r < 0.8)] = 'neo_train'
    split[nw & (r >= 0.8)] = 'neo_val'
    split[(df['is_neo'] & (df['src'] == 'other')).to_numpy()] = 'neo_test'
    df['split'] = split
    df = df[df['split'] != ''].copy()
    if a.max_pretrain:
        pt = np.flatnonzero(df['split'].to_numpy() == 'pretrain')
        drop = rng.choice(pt, size=max(0, len(pt) - a.max_pretrain), replace=False)
        df = df.drop(df.index[drop])
    df = df.reset_index(drop=True)

    # ---- colour tokens ----------------------------------------------
    tr = df['split'].isin(['pretrain', 'neo_train']).to_numpy()
    def vocab(col, min_count=20):
        from collections import Counter
        c = Counter()
        for v in df.loc[tr, col]:
            c.update(L(v))
        keep = [k for k, n in c.most_common() if n >= min_count]
        return {k: i + 1 for i, k in enumerate(keep)}      # 0 = unknown/rare
    V = {k: vocab('colors.' + k) for k in ['index', 'facility', 'phot_sys', 'technique']}
    # per-index standardisation from training objects
    vals = {}
    for idx, val in zip(df.loc[tr, 'colors.index'], df.loc[tr, 'colors.color.value']):
        for k, v in zip(L(idx), L(val)):
            if v is not None and np.isfinite(v):
                vals.setdefault(k, []).append(v)
    stats = {k: (float(np.median(v)), float(np.std(v) + 1e-3)) for k, v in vals.items() if len(v) >= 20}

    N = len(df)
    tok_num = np.zeros((N, MAXTOK, 3), np.float32)       # z-value, log10 err, raw err
    tok_cat = np.zeros((N, MAXTOK, 4), np.int64)         # index, facility, phot_sys, technique
    mask = np.zeros((N, MAXTOK), bool)
    ntok = np.zeros(N, np.int64)
    best_err = np.full(N, np.nan, np.float32)
    for n, row in enumerate(df[['colors.index', 'colors.color.value', 'colors.color.error.min',
                                'colors.color.error.max', 'colors.facility', 'colors.phot_sys',
                                'colors.technique']].itertuples(index=False)):
        idx, val, emin, emax, fac, ps, te = (L(x) for x in row)
        toks = []
        for t in range(len(idx)):
            v = val[t] if t < len(val) else None
            if v is None or not np.isfinite(v) or idx[t] not in stats:
                continue
            e = np.nanmax([abs(emin[t]) if t < len(emin) and emin[t] is not None else np.nan,
                           abs(emax[t]) if t < len(emax) and emax[t] is not None else np.nan])
            if not np.isfinite(e) or e <= 0:
                e = 0.1
            e = float(np.clip(e, 0.005, 2.0))
            mu, sd = stats[idx[t]]
            toks.append((e, (v - mu) / sd, idx[t], fac[t] if t < len(fac) else None,
                         ps[t] if t < len(ps) else None, te[t] if t < len(te) else None))
        toks.sort(key=lambda z: z[0])                     # keep the most precise
        toks = toks[:MAXTOK]
        for k, (e, z, ix, f, p, tq) in enumerate(toks):
            tok_num[n, k] = (np.clip(z, -10, 10), np.log10(e), e)
            tok_cat[n, k] = (V['index'].get(ix, 0), V['facility'].get(f, 0),
                             V['phot_sys'].get(p, 0), V['technique'].get(tq, 0))
            mask[n, k] = True
        ntok[n] = len(toks)
        g = [e for (e, z, ix, *_ ) in toks if ix in ('g-i', 'g-r')]
        best_err[n] = min(g) if g else np.nan

    # ---- orbit / context features ---------------------------------------
    cls = df['class'].astype(str)
    groups = ['NEA', 'Mars-Crosser', 'Hungaria', 'Phocaea', 'MB>Inner', 'MB>Middle', 'MB>Outer',
              'MB>Hilda', 'MB>Cybele', 'Trojan', 'KBO', 'Centaur']
    onehot = np.stack([cls.str.startswith(g).to_numpy() for g in groups], 1).astype(np.float32)
    q = df['a'] * (1 - df['e'])
    orb = np.stack([np.log10(df['a'].clip(0.3, 100)), df['e'].clip(0, 1), np.sin(np.radians(df['i'])),
                    np.log10(q.clip(0.05, 100)), df['TJ'].fillna(3.0).clip(-2, 8) / 3.0,
                    (df['H'] - 15.0) / 4.0], 1).astype(np.float32)
    orb = np.concatenate([orb, onehot], 1)

    out = dict(
        tok_num=torch.tensor(tok_num), tok_cat=torch.tensor(tok_cat), mask=torch.tensor(mask),
        orb=torch.tensor(orb), H=torch.tensor(df['H'].to_numpy(np.float32)),
        Herr=torch.tensor(df['Herr'].to_numpy(np.float32)),
        logD=torch.tensor(df['logD'].to_numpy(np.float32)),
        s_logD=torch.tensor(df['s_logD'].to_numpy(np.float32)),
        is_neo=torch.tensor(df['is_neo'].to_numpy()), ntok=torch.tensor(ntok),
        best_err=torch.tensor(best_err),
        split=df['split'].to_numpy().tolist(), name=df['id'].astype(str).tolist(),
        vocab_sizes={k: len(v) + 1 for k, v in V.items()}, colour_stats=stats,
    )
    torch.save(out, a.out)
    s = pd.Series(out['split']).value_counts()
    print('objects per split:\n', s.to_string())
    print('with >=1 colour token per split:\n',
          pd.Series(out['split'])[ntok > 0].value_counts().to_string())

if __name__ == '__main__':
    main()
