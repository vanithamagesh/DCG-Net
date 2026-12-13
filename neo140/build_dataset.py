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
import argparse, glob, json, os
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch

MAXTOK = 48          # up to 16 catalogue colours + 6 ZTF phase-curve fits + 26 ZTF detections
MAX_CAT, MAX_DET = 16, 26
LN10 = np.log(10.0)

def L(x):
    return list(x) if x is not None else []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bft', required=True)
    ap.add_argument('--jpl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-pretrain', type=int, default=0, help='subsample pretrain set (0 = all)')
    ap.add_argument('--ssoft', help='Fink SSOFT SHG1G2 parquet (ZTF g/r phase-curve fits)')
    ap.add_argument('--fink', nargs='*', default=[], help='directories of fink_fetch.py detection parts')
    ap.add_argument('--pairs', help='ztf_pairs.py CSV: same-night ZTF g-r colour on the SDSS scale')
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

    # ---- photometry tokens --------------------------------------------
    # every token: (index, value, error, phase_deg, facility, phot_sys, technique)
    df['qkey'] = np.where(df['number'].notna(), df['number'].fillna(0).astype('int64').astype(str),
                          df['id'].astype(str).str.replace('_', ' '))
    tokens = [[] for _ in range(len(df))]
    for n, row in enumerate(df[['colors.index', 'colors.color.value', 'colors.color.error.min',
                                'colors.color.error.max', 'colors.facility', 'colors.phot_sys',
                                'colors.technique']].itertuples(index=False)):
        idx, val, emin, emax, fac, ps, te = (L(x) for x in row)
        toks = []
        for t in range(len(idx)):
            v = val[t] if t < len(val) else None
            if v is None or not np.isfinite(v):
                continue
            es = [abs(x) for x in (emin[t] if t < len(emin) else None, emax[t] if t < len(emax) else None)
                  if x is not None and np.isfinite(x)]
            e = max(es) if es else 0.1
            toks.append((idx[t], v, e, 0.0, fac[t] if t < len(fac) else None,
                         ps[t] if t < len(ps) else None, te[t] if t < len(te) else None))
        toks.sort(key=lambda z: z[2])
        tokens[n] += toks[:MAX_CAT]
    n_cat = np.array([len(t) for t in tokens])

    n_pair = np.zeros(len(df), np.int64)
    if a.pairs:
        pr = pd.read_csv(a.pairs, dtype={'qkey': str}).set_index('qkey')
        pos = {k: i for i, k in enumerate(df['qkey'])}
        for k, r in pr.iterrows():
            n = pos.get(k)
            if n is None:
                continue
            # same colour index as SDSS g-r, so the encoder reuses what it learned there
            tokens[n].insert(0, ('g-r', float(r['gr_sdss']), float(r['gr_err']), float(r['mean_phase']),
                                 'ZTF-pairs', 'AB', 'PAIR'))
            n_pair[n] = 1

    n_fit = np.zeros(len(df), np.int64)
    if a.ssoft:
        so = pd.read_parquet(a.ssoft)
        so = so[so['status'] == 2]
        so['qkey'] = np.where(pd.to_numeric(so['sso_number'], errors='coerce').notna(),
                              pd.to_numeric(so['sso_number'], errors='coerce').fillna(0).astype('int64').astype(str),
                              so['sso_name'].astype(str))
        so = so.drop_duplicates('qkey').set_index('qkey')
        pos = {k: i for i, k in enumerate(df['qkey'])}
        for k, r in so.iterrows():
            n = pos.get(k)
            if n is None:
                continue
            ph = float(r['max_phase'])
            add = []
            eHg, eHr = r['err_H_1'], r['err_H_2']
            if np.isfinite(r['H_1']) and np.isfinite(r['H_2']) and np.isfinite(eHg) and np.isfinite(eHr):
                add.append(('ztf_Hg-Hr', r['H_1'] - r['H_2'], float(np.hypot(eHg, eHr)), ph))
                add.append(('ztf_Hr-Hcat', r['H_2'] - df['H'].iat[n], float(np.hypot(eHr, df['Herr'].iat[n])), ph))
            for b, f in ((1, 'g'), (2, 'r')):
                for gname in ('G1', 'G2'):
                    v, e = r[f'{gname}_{b}'], r[f'err_{gname}_{b}']
                    if np.isfinite(v) and np.isfinite(e):
                        add.append((f'ztf_{gname}_{f}', v, float(e), ph))
            for (ix, v, e, ph_) in add:
                tokens[n].append((ix, float(v), e, ph_, 'ZTF-SSOFT', 'AB', 'SHG1G2'))
            n_fit[n] = len(add)

    n_det = np.zeros(len(df), np.int64)
    if a.fink:
        parts = [pd.read_parquet(f) for d in a.fink for f in sorted(glob.glob(os.path.join(d, 'part_*.parquet')))]
        det = pd.concat([p for p in parts if len(p)], ignore_index=True)
        det = det[np.isfinite(det['reduced_mag']) & (det['mag_err'] > 0) & (det['mag_err'] < 0.5)]
        pos = {k: i for i, k in enumerate(df['qkey'])}
        rng2 = np.random.default_rng(a.seed)
        for q, g in det.groupby('query'):
            n = pos.get(str(q))
            if n is None:
                continue
            Hc = df['H'].iat[n]
            per = MAX_DET // 2
            pick = []
            for fid in (1, 2):
                gf = g[g['fid'] == fid]
                if len(gf) > per:
                    gf = gf.iloc[rng2.choice(len(gf), per, replace=False)]
                pick.append(gf)
            g = pd.concat(pick)
            for r in g.itertuples(index=False):
                tokens[n].append(('ztf_det_' + ('g' if r.fid == 1 else 'r'), r.reduced_mag - Hc,
                                  float(r.mag_err), float(r.phase), 'ZTF', 'AB', 'DET'))
            n_det[n] = len(g)

    # ---- vocabularies and per-index standardisation (training objects only)
    tr = df['split'].isin(['pretrain', 'neo_train']).to_numpy()
    from collections import Counter
    cnt = {k: Counter() for k in ('index', 'facility', 'phot_sys', 'technique')}
    vals = {}
    for n in np.flatnonzero(tr):
        for (ix, v, e, ph, f, p, tq) in tokens[n]:
            cnt['index'][ix] += 1; cnt['facility'][f] += 1; cnt['phot_sys'][p] += 1; cnt['technique'][tq] += 1
            vals.setdefault(ix, []).append(v)
    V = {k: {x: i + 1 for i, (x, c) in enumerate(cnt[k].most_common()) if c >= 20} for k in cnt}
    for k in V:
        V[k] = {x: i + 1 for i, x in enumerate(V[k])}
    stats = {k: (float(np.median(v)), float(np.std(np.clip(v, np.percentile(v, 1), np.percentile(v, 99))) + 1e-3))
             for k, v in vals.items() if len(v) >= 20}

    N = len(df)
    tok_num = np.zeros((N, MAXTOK, 3), np.float32)       # z-value, log10 err, phase/30
    tok_cat = np.zeros((N, MAXTOK, 4), np.int64)         # index, facility, phot_sys, technique
    mask = np.zeros((N, MAXTOK), bool)
    ntok = np.zeros(N, np.int64)
    best_err = np.full(N, np.nan, np.float32)
    for n in range(N):
        toks = [t for t in tokens[n] if t[0] in stats][:MAXTOK]
        for k, (ix, v, e, ph, f, p, tq) in enumerate(toks):
            mu, sd = stats[ix]
            e = float(np.clip(e if np.isfinite(e) and e > 0 else 0.1, 0.005, 5.0))
            tok_num[n, k] = (np.clip((v - mu) / sd, -10, 10), np.log10(e), ph / 30.0)
            tok_cat[n, k] = (V['index'].get(ix, 0), V['facility'].get(f, 0),
                             V['phot_sys'].get(p, 0), V['technique'].get(tq, 0))
            mask[n, k] = True
        ntok[n] = len(toks)
        g = [t[2] for t in toks if t[0] in ('g-i', 'g-r')]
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
        best_err=torch.tensor(best_err), n_cat=torch.tensor(n_cat), n_fit=torch.tensor(n_fit),
        n_det=torch.tensor(n_det), n_pair=torch.tensor(n_pair),
        split=df['split'].to_numpy().tolist(), name=df['id'].astype(str).tolist(),
        vocab_sizes={k: len(v) + 1 for k, v in V.items()}, colour_stats=stats,
    )
    torch.save(out, a.out)
    s = pd.Series(out['split']).value_counts()
    print('objects per split:\n', s.to_string())
    sp = pd.Series(out['split'])
    print(pd.DataFrame({'objects': sp.value_counts(), 'any_photometry': sp[ntok > 0].value_counts(),
                        'catalogue_colours': sp[n_cat > 0].value_counts(), 'ztf_fit': sp[n_fit > 0].value_counts(),
                        'ztf_detections': sp[n_det > 0].value_counts(),
                        'ztf_pair_colour': sp[n_pair > 0].value_counts()}).fillna(0).astype(int).to_string())

if __name__ == '__main__':
    main()
