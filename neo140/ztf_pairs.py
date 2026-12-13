"""Per-object g-r colour from same-night ZTF g/r detection pairs.

1. Pair each ZTF g detection with the nearest r detection of the same object
   taken within --max-dt days (default 0.05 d = 72 min); colour of a pair =
   reduced g - reduced r.  Short separations cancel most of the rotational
   brightness change; the rest shows up as scatter between pairs.
2. Phase reddening: one global slope of colour vs phase angle, fitted within
   objects (object means removed), used to correct every pair to phase 0.
3. Per object: weighted median of pair colours; uncertainty = max(robust
   scatter / sqrt(n), photometric error / sqrt(n), 0.02 mag).
4. Calibration to the SDSS g-r scale with a robust linear fit on objects that
   have both a precise SDSS g-r (error < 0.05, SsODNet) and a precise ZTF pair
   colour (error < 0.03).

Output CSV: qkey, gr_sdss, gr_err, n_pairs, mean_phase, gr_ztf0
Usage: python ztf_pairs.py --fink DIR [DIR ...] --bft ssoBFT.parquet --out pairs.csv
"""
import argparse, glob, os
import numpy as np, pandas as pd, pyarrow.parquet as pq


def wmedian(x, w):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fink', nargs='+', required=True); ap.add_argument('--bft', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--max-dt', type=float, default=0.05)
    a = ap.parse_args()
    parts = [pd.read_parquet(f) for d in a.fink for f in glob.glob(os.path.join(d, 'part_*.parquet'))]
    det = pd.concat([p for p in parts if len(p)], ignore_index=True)
    for c in ['jd', 'mag', 'mag_err', 'phase', 'reduced_mag']:
        det[c] = pd.to_numeric(det[c], errors='coerce')
    det['fid'] = pd.to_numeric(det['fid'], errors='coerce')
    det = det[(det.mag_err > 0) & (det.mag_err < 0.3) & np.isfinite(det.reduced_mag)]

    pairs = []
    for q, g in det.groupby('query'):
        G, R = g[g.fid == 1], g[g.fid == 2]
        if len(G) == 0 or len(R) == 0:
            continue
        dt = np.abs(G.jd.values[:, None] - R.jd.values[None, :])
        j = dt.argmin(1); ok = dt[np.arange(len(G)), j] <= a.max_dt
        if not ok.any():
            continue
        Gi, Ri = G[ok], R.iloc[j[ok]]
        pairs.append(pd.DataFrame(dict(
            query=str(q), c=Gi.reduced_mag.values - Ri.reduced_mag.values,
            e=np.hypot(Gi.mag_err.values, Ri.mag_err.values),
            phase=0.5 * (Gi.phase.values + Ri.phase.values))))
    P = pd.concat(pairs, ignore_index=True)
    P = P[np.abs(P.c - P.c.median()) < 1.5]                      # drop gross outliers

    # global phase-reddening slope, within objects
    dc = P.c - P.groupby('query').c.transform('median')
    da = P.phase - P.groupby('query').phase.transform('mean')
    m = np.abs(dc) < 0.5
    beta = float(np.sum(dc[m] * da[m]) / np.sum(da[m] ** 2))
    P['c0'] = P.c - beta * P.phase
    print(f'pairs: {len(P)} over {P["query"].nunique()} objects; phase-reddening slope {beta*1000:.2f} mmag/deg')

    rows = []
    for q, g in P.groupby('query'):
        w = 1 / g.e.values ** 2
        c = wmedian(g.c0.values, w)
        n = len(g)
        mad = 1.4826 * np.median(np.abs(g.c0.values - c)) if n > 1 else 0.2
        err = max(mad / np.sqrt(n), np.sqrt(1 / w.sum()), 0.02)
        rows.append(dict(qkey=q, gr_ztf0=c, gr_err=err, n_pairs=n, mean_phase=g.phase.mean()))
    O = pd.DataFrame(rows)

    # calibrate to SDSS g-r using objects with both
    t = pq.read_table(a.bft, columns=['id', 'number', 'colors.index', 'colors.color.value', 'colors.color.error.max',
                                      'colors.facility']).to_pandas()
    t['qkey'] = np.where(t['number'].notna(), t['number'].fillna(0).astype('int64').astype(str), t['id'].str.replace('_', ' '))
    t = t[t.qkey.isin(set(O.qkey))]
    sd = {}
    for r in t.itertuples(index=False):
        idx, val, err, fac = (list(x) if x is not None else [] for x in (r[2], r[3], r[4], r[5]))
        v = [(vv, abs(e)) for i, vv, e, f in zip(idx, val, err, fac)
             if i == 'g-r' and f == 'SDSS' and vv is not None and np.isfinite(vv) and e is not None and np.isfinite(e)]
        if v:
            sd[r.qkey] = min(v, key=lambda z: z[1])
    # precise objects only: noisy colours on either axis flatten the fitted slope
    C = O[O.qkey.isin(sd)].copy()
    C['sdss'] = C.qkey.map(lambda k: sd[k][0]); C['sdss_err'] = C.qkey.map(lambda k: sd[k][1])
    C = C[(C.sdss_err < 0.05) & (C.gr_err < 0.03)]
    if len(C) >= 20:
        x, y = C.gr_ztf0.values, C.sdss.values
        b, a0 = np.polyfit(x, y, 1)
        for _ in range(3):                                     # iterative clipping
            r = y - (a0 + b * x); k = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r))
            b, a0 = np.polyfit(x[k], y[k], 1)
        b = float(np.clip(b, 0.5, 1.5))
    else:
        b, a0 = 1.0, float(np.median(C.sdss - C.gr_ztf0)) if len(C) else 0.0
    O['gr_sdss'] = a0 + b * O.gr_ztf0
    O['gr_err'] = O.gr_err * abs(b)
    resid = (C.sdss - (a0 + b * C.gr_ztf0)) if len(C) else pd.Series(dtype=float)
    print(f'calibration on {len(C)} objects: g-r_SDSS = {a0:.3f} + {b:.3f} * g-r_ZTF,0 ; '
          f'robust scatter {1.4826*np.median(np.abs(resid - resid.median())) if len(resid) else float("nan"):.3f} mag')
    O[['qkey', 'gr_sdss', 'gr_err', 'n_pairs', 'mean_phase', 'gr_ztf0']].to_csv(a.out, index=False)
    print(f'objects with a pair colour: {len(O)} ; median error {O.gr_err.median():.3f} mag')


if __name__ == '__main__':
    main()
