"""Real NEOWISE infrared images of asteroids.

For each object: IRSA's Moving Object Search Tool (MOST) lists the NEOWISE
single exposures that contain it, with its predicted position in each. The
visit (frames within a day of each other) where it was brightest is selected,
the W1 (3.4 um) and W2 (4.6 um) frames are read from IRSA's public AWS bucket,
and the cutouts are shown as a single exposure and as a stack aligned on the
asteroid's predicted motion (stars smear, the asteroid adds up).

Usage: python neowise_images.py --obj 363305 "2002 NV16" --obj ... --cache DIR --out fig.png
"""
import argparse, os, io, re, json
import numpy as np, pandas as pd, requests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
import warnings
warnings.simplefilter('ignore', FITSFixedWarning)

MOST = 'https://irsa.ipac.caltech.edu/cgi-bin/MOST/nph-most'
S3 = 'https://nasa-irsa-wise.s3.us-west-2.amazonaws.com/wise/neowiser/images/p1bm_frm'
HALF = 20                      # cutout half-size in pixels (2.75"/pix -> ~1.9')


def most(num, cache):
    f = os.path.join(cache, f'most_neowiser_{num}.txt')
    if not os.path.exists(f):
        r = requests.get(MOST, params=dict(catalog='wise_neowiser', input_type='name_input', obj_name=str(num),
                                           obj_type='Asteroid', output_mode='Brief'), timeout=900)
        r.raise_for_status(); open(f, 'w').write(r.text)
    L = open(f).read().splitlines()
    head = [l for l in L if l.startswith('|')]
    if not head:
        return pd.DataFrame()
    pos = [i for i, ch in enumerate(head[0]) if ch == '|']
    cols = [head[0][p + 1:q].strip() for p, q in zip(pos[:-1], pos[1:])]
    rows = [[l[p:q].strip() for p, q in zip(pos[:-1], pos[1:])] for l in L if l.strip() and l[0] not in '\\|']
    d = pd.DataFrame(rows, columns=cols)
    for c in ['ra_obj', 'dec_obj', 'sun_dist', 'geo_dist', 'phase', 'vmag', 'mjd_obs']:
        d[c] = d[c].astype(float)
    d['band'] = d['band'].astype(int); d['frame_num'] = d['frame_num'].astype(int)
    return d


def frame(scan, fnum, band, cache):
    name = f'{scan}{fnum:03d}-w{band}-int-1b.fits'
    f = os.path.join(cache, name)
    if not os.path.exists(f):
        r = requests.get(f'{S3}/{scan[-2:]}/{scan}/{fnum:03d}/{name}', timeout=300)
        r.raise_for_status(); open(f, 'wb').write(r.content)
    with fits.open(f) as h:
        return h[0].data.astype(float), WCS(h[0].header), h[0].header


def cut(img, w, ra, dec):
    x, y = w.all_world2pix(ra, dec, 0)
    xi, yi = int(round(float(x))), int(round(float(y)))
    out = np.full((2 * HALF + 1, 2 * HALF + 1), np.nan)
    y0, y1, x0, x1 = yi - HALF, yi + HALF + 1, xi - HALF, xi + HALF + 1
    sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(y1, img.shape[0]), min(x1, img.shape[1])
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out - np.nanmedian(out)


def visit(d, nmax):
    d = d.sort_values('mjd_obs').copy()
    d['grp'] = (d.mjd_obs.diff() > 1.0).cumsum()
    g = d.groupby('grp').agg(v=('vmag', 'median'), n=('scan_id', 'nunique'))
    g = g[g.n >= 4]
    best = g.v.idxmin() if len(g) else d.groupby('grp').vmag.median().idxmin()
    v = d[d.grp == best]
    keys = v.drop_duplicates(['scan_id', 'frame_num']).sort_values('vmag').head(nmax)
    return v[v.set_index(['scan_id', 'frame_num']).index.isin(keys.set_index(['scan_id', 'frame_num']).index)]


def stretch(a, lo=-2.0, hi=7.0):
    """Linear stretch in units of the robust noise (MAD), blank pixels at the background."""
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros_like(a)
    m = np.median(v); s = 1.4826 * np.median(np.abs(v - m)) + 1e-9
    return np.clip((np.nan_to_num(a, nan=m) - m - lo * s) / ((hi - lo) * s), 0, 1)


def snr(stack, r=2):
    c = HALF
    yy, xx = np.mgrid[:stack.shape[0], :stack.shape[1]]
    rr = np.hypot(yy - c, xx - c)
    ap, bg = stack[rr <= r], stack[(rr > 6) & (rr < 12)]
    bg = bg[np.isfinite(bg)]
    sd = 1.4826 * np.median(np.abs(bg - np.median(bg)))
    return (np.nansum(ap) - np.median(bg) * np.isfinite(ap).sum()) / (sd * np.sqrt(np.isfinite(ap).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', nargs=2, action='append', required=True, metavar=('NUM', 'LABEL'))
    ap.add_argument('--info', help='JSON {label: caption line} with diameters, from the caller')
    ap.add_argument('--nmax', type=int, default=12)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
    info = json.load(open(a.info)) if a.info else {}
    res = []
    for num, lab in a.obj:
        d = most(num, a.cache)
        if d.empty:
            print(lab, 'no NEOWISE frames'); continue
        v = visit(d, a.nmax)
        row = {'label': lab, 'date': v.date_obs.iloc[0], 'vmag': v.vmag.median(), 'phase': v.phase.median(),
               'geo': v.geo_dist.median(), 'n': v.drop_duplicates(['scan_id', 'frame_num']).shape[0]}
        for band in (1, 2):
            cuts, cuts_sky = [], []
            vb = v[v.band == band]
            ref = vb.iloc[len(vb) // 2]
            for _, f in vb.iterrows():
                img, w, h = frame(f.scan_id, f.frame_num, band, a.cache)
                cuts.append(cut(img, w, f.ra_obj, f.dec_obj))
                cuts_sky.append(cut(img, w, ref.ra_obj, ref.dec_obj))
            st = np.nanmedian(np.array(cuts), axis=0)
            row[f'w{band}_single'] = cuts[int(np.argmin([np.isnan(c).sum() for c in cuts]))]   # most complete frame
            row[f'w{band}_stack'] = st
            row[f'w{band}_sky'] = np.nanmedian(np.array(cuts_sky), axis=0)
            row[f'w{band}_snr'] = snr(st)
        print(f"{lab}: {row['date']} V={row['vmag']:.1f} phase={row['phase']:.0f} geo={row['geo']:.3f} au "
              f"n={row['n']} SNR W1={row['w1_snr']:.1f} W2={row['w2_snr']:.1f}")
        res.append(row)
    cols = [('w2_single', 'W2 4.6 µm, one exposure'), ('w2_sky', 'W2 stack on sky'),
            ('w2_stack', 'W2 stack on asteroid'), ('w1_stack', 'W1 3.4 µm stack on asteroid')]
    fig, axs = plt.subplots(len(res), len(cols), figsize=(7.2, 1.8 * len(res)), squeeze=False)
    for i, r in enumerate(res):
        for j, (k, t) in enumerate(cols):
            ax = axs[i, j]
            ax.imshow(stretch(r[k]), cmap='gray', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if k != 'w2_sky':
                ax.add_patch(plt.Circle((HALF, HALF), 3.2, fill=False, color='#E69F00', lw=1.0))
            if i == 0:
                ax.set_title(t, fontsize=7)
            if k.endswith('stack'):
                ax.text(1, 1, f"S/N {r[k[:2] + '_snr']:.0f}", color='w', fontsize=6, va='bottom')
        cap = info.get(r['label'], '')
        axs[i, 0].set_ylabel(f"{r['label']}\n{cap}\n{r['date'][:10]}, {r['n']} exp.\nV {r['vmag']:.1f}, "
                             f"{r['geo']:.2f} au, phase {r['phase']:.0f}°", fontsize=6.5, rotation=0,
                             ha='right', va='center', labelpad=4)
    fig.tight_layout(w_pad=0.3, h_pad=0.6); fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
