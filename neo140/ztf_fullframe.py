"""Full-frame ZTF science images of an asteroid on one night, from IRSA.

IRSA's Moving Object Search Tool (catalog ztf) gives every ZTF quadrant image that
contains the asteroid on the chosen night, with its predicted position; the full
science images (3072 x 3080 pixels, 1.01"/pixel, about 0.87 deg on a side) are
downloaded from IRSA's ZTF archive, and IRSA's image metadata gives the outline of
all quadrants of the same camera exposure.

Panels: (a) the camera footprint of the first exposure, with the quadrant holding the
asteroid; (b) that full quadrant image, with the night's track; (c) a 10-arcmin region
with the predicted positions at all exposure times; bottom row: 2-arcmin cutouts at
each exposure, centred on the asteroid.

Usage: python ztf_fullframe.py --obj 363305 "2002 NV16" --night 2024-11-21 --cache DIR --out fig.png
"""
import argparse, os, time
import numpy as np, pandas as pd, requests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from astropy.io import fits
from scipy.ndimage import median_filter
from astropy.wcs import WCS, FITSFixedWarning
import warnings
warnings.simplefilter('ignore', FITSFixedWarning)

MOST = 'https://irsa.ipac.caltech.edu/cgi-bin/MOST/nph-most'
IBE = 'https://irsa.ipac.caltech.edu/ibe'
BAND = {'zg': 'g', 'zr': 'r', 'zi': 'i'}


def table(text):
    L = text.splitlines(); h = [l for l in L if l.startswith('|')]
    pos = [i for i, c in enumerate(h[0]) if c == '|']
    cols = [h[0][p + 1:q].strip() for p, q in zip(pos[:-1], pos[1:])]
    return pd.DataFrame([[l[p:q].strip() for p, q in zip(pos[:-1], pos[1:])] for l in L if l.strip() and l[0] not in '\\|'],
                        columns=cols)


def fetch(url, f, params=None, timeout=600):
    for k in range(4):
        if os.path.exists(f):
            return f
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 404:
                return None                                   # listed by MOST but not in the archive
            r.raise_for_status(); open(f, 'wb').write(r.content)
        except requests.RequestException as e:
            print('retry', os.path.basename(f), e.__class__.__name__); time.sleep(5 * (k + 1))
    if not os.path.exists(f):
        raise RuntimeError(f'could not fetch {url}')
    return f


def frames(num, night, cache):
    d0 = pd.Timestamp(night)
    f = fetch(MOST, os.path.join(cache, f'most_ztf_{num}_{night}.txt'),
              dict(catalog='ztf', input_type='name_input', obj_name=str(num), obj_type='Asteroid', output_mode='Brief',
                   obs_begin=str(d0.date()), obs_end=str((d0 + pd.Timedelta(days=1)).date())))
    d = table(open(f).read())
    for c in ['ra_obj', 'dec_obj', 'vmag', 'obsjd', 'phase', 'geo_dist']:
        d[c] = d[c].astype(float)
    d = d[d.obsdate.str.startswith(night)].sort_values('obsjd').drop_duplicates('filefracday')
    return d.reset_index(drop=True)


def sciimg(r, cache):
    ff = r.filefracday
    name = f"ztf_{ff}_{int(r.field):06d}_{r.filtercode}_c{int(r.ccdid):02d}_o_q{int(r.qid)}_sciimg.fits"
    f = fetch(f"{IBE}/data/ztf/products/sci/{ff[:4]}/{ff[4:8]}/{ff[8:]}/{name}", os.path.join(cache, name))
    if f is None:
        print('not in archive:', name); return None
    with fits.open(f) as h:
        return h[0].data.astype(float), WCS(h[0].header), h[0].header


def footprint(expid, cache):
    f = fetch(f'{IBE}/search/ztf/products/sci', os.path.join(cache, f'expid_{expid}.csv'),
              dict(ct='csv', WHERE=f'expid={expid}'))
    return pd.read_csv(f)


def norm(a, lo=-1.5, hi=12.0):
    v = a[np.isfinite(a)]
    m = np.median(v); s = 1.4826 * np.median(np.abs(v - m)) + 1e-9
    x = np.clip((np.nan_to_num(a, nan=m) - m) / s, lo, hi)
    return np.arcsinh(x - lo) / np.arcsinh(hi - lo)


def cut(img, w, ra, dec, half):
    x, y = w.all_world2pix(ra, dec, 0); xi, yi = int(round(float(x))), int(round(float(y)))
    out = np.full((2 * half + 1, 2 * half + 1), np.nan)
    y0, x0 = yi - half, xi - half
    sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(yi + half + 1, img.shape[0]), min(xi + half + 1, img.shape[1])
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, (xi - half, yi - half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', nargs=2, required=True, metavar=('NUM', 'LABEL'))
    ap.add_argument('--night', required=True, help='YYYY-MM-DD (UT)')
    ap.add_argument('--zoom', type=float, default=2.0, help='bottom-row cutout size, arcmin')
    ap.add_argument('--region', type=float, default=10.0, help='panel c size, arcmin')
    ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
    num, lab = a.obj
    d = frames(num, a.night, a.cache)
    print(d[['obsdate', 'field', 'ccdid', 'qid', 'filtercode', 'ra_obj', 'dec_obj', 'vmag']].to_string())
    imgs = [sciimg(r, a.cache) for _, r in d.iterrows()]
    keep = [i for i, x in enumerate(imgs) if x is not None]
    d = d.iloc[keep].reset_index(drop=True); imgs = [imgs[i] for i in keep]
    def margin(x):                                   # smallest distance of the track to the image edge
        img, w, _ = x
        p = np.array([w.all_world2pix(q.ra_obj, q.dec_obj, 0) for _, q in d.iterrows()], dtype=float)
        return np.min([p[:, 0], p[:, 1], img.shape[1] - p[:, 0], img.shape[0] - p[:, 1]])
    k = int(np.argmax([margin(x) for x in imgs]))    # base frame: holds the whole track best
    r0 = d.iloc[k]; img0, w0, h0 = imgs[k]
    fp = footprint(int(r0.expid), a.cache)

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, max(3, len(d)), height_ratios=[1.35, 1], hspace=0.28, wspace=0.08)
    top = gs[0, :].subgridspec(1, 3, wspace=0.18)
    # (a) camera footprint
    ax = fig.add_subplot(top[0])
    for _, q in fp.iterrows():
        xy = np.array([[q.ra1, q.dec1], [q.ra2, q.dec2], [q.ra3, q.dec3], [q.ra4, q.dec4]])
        hit = (q.ccdid == int(r0.ccdid)) and (q.qid == int(r0.qid))
        ax.add_patch(Polygon(xy, closed=True, fc='#E69F00' if hit else '#d9d9d9', ec='#555', lw=0.3))
    ax.plot(r0.ra_obj, r0.dec_obj, 'k+', ms=6, mew=0.8)
    ax.set_xlim(fp[['ra1', 'ra2', 'ra3', 'ra4']].values.max() + 0.3, fp[['ra1', 'ra2', 'ra3', 'ra4']].values.min() - 0.3)
    ax.set_ylim(fp[['dec1', 'dec2', 'dec3', 'dec4']].values.min() - 0.3, fp[['dec1', 'dec2', 'dec3', 'dec4']].values.max() + 0.3)
    ax.set_aspect(1 / np.cos(np.radians(r0.dec_obj)))
    ax.set_xlabel('RA (deg)', fontsize=6.5); ax.set_ylabel('Dec (deg)', fontsize=6.5); ax.tick_params(labelsize=5.5)
    ax.set_title(f'(a) ZTF camera, field {int(r0.field)}\n{len(fp)} quadrants, ~47 deg²', fontsize=7)
    # (b) full quadrant
    ax = fig.add_subplot(top[1])
    b = 4
    ny, nx = (img0.shape[0] // b) * b, (img0.shape[1] // b) * b
    small = np.nanmedian(img0[:ny, :nx].reshape(ny // b, b, nx // b, b), axis=(1, 3))
    small = small - median_filter(np.nan_to_num(small, nan=np.nanmedian(small)), size=31)   # remove scattered-light gradient
    ax.imshow(norm(small, -1.5, 25), cmap='gray', origin='lower', interpolation='nearest')
    px = np.array([w0.all_world2pix(r.ra_obj, r.dec_obj, 0) for _, r in d.iterrows()], dtype=float) / b
    reg = a.region * 60 / 1.012 / b
    cx, cy = px.mean(axis=0)
    ax.add_patch(Rectangle((cx - reg / 2, cy - reg / 2), reg, reg, fill=False, ec='#E69F00', lw=0.9))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(b) full quadrant c{int(r0.ccdid):02d} q{int(r0.qid)}, ZTF-{BAND[r0.filtercode]}, {r0.obsdate[11:16]} UT\n"
                 f"3072 × 3080 px, 0.87° × 0.87°", fontsize=7)
    # (c) region with the night's track, from the first frame
    ax = fig.add_subplot(top[2])
    ra_c, dec_c = d.ra_obj.mean(), d.dec_obj.mean()
    half = int(a.region * 60 / 1.012 / 2)
    c, (ox, oy) = cut(img0, w0, ra_c, dec_c, half)
    c = c - median_filter(np.nan_to_num(c, nan=np.nanmedian(c)), size=61)
    ax.imshow(norm(c), cmap='gray', origin='lower', interpolation='nearest')
    for i, (_, r) in enumerate(d.iterrows()):
        x, y = w0.all_world2pix(r.ra_obj, r.dec_obj, 0)
        x, y = float(x) - ox, float(y) - oy
        if i == k:
            ax.add_patch(Circle((x, y), 14, fill=False, ec='#E69F00', lw=0.9))
        else:
            ax.plot(x, y, marker='+', color='#56B4E9', ms=6, mew=0.9)
        ax.text(x + 18, y, r.obsdate[11:16], color='#E69F00' if i == k else '#56B4E9', fontsize=5.5, va='center')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'(c) {a.region:.0f}′ region of (b), {r0.obsdate[11:16]} UT\npredicted positions (UT)', fontsize=7)
    # bottom row: zooms at each exposure, centred on the asteroid
    zh = int(a.zoom * 60 / 1.012 / 2)
    for i, ((_, r), (img, w, h)) in enumerate(zip(d.iterrows(), imgs)):
        ax = fig.add_subplot(gs[1, i])
        c, _ = cut(img, w, r.ra_obj, r.dec_obj, zh)
        ax.imshow(norm(c), cmap='gray', origin='lower', interpolation='nearest')
        ax.add_patch(Circle((zh, zh), 7, fill=False, ec='#E69F00', lw=0.9))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r.obsdate[11:19]} UT, ZTF-{BAND[r.filtercode]}\nfield {int(r.field)} c{int(r.ccdid):02d} q{int(r.qid)}",
                     fontsize=6)
    fig.suptitle(f"{lab}, {a.night}: {len(d)} ZTF exposures over {(d.obsjd.max() - d.obsjd.min()) * 24:.1f} h "
                 f"(predicted V {d.vmag.median():.1f}, phase {d.phase.median():.0f}°); bottom: {a.zoom:.0f}′ cutouts centred on the asteroid",
                 fontsize=7.5, y=0.96)
    fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
