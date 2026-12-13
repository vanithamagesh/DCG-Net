"""Real Spitzer/IRAC 4.5 um images of NEOs from the observations behind their infrared diameters.

For each object: IRSA's Moving Object Search Tool (catalog spitzer_bcd, limited to a
date range) gives the Spitzer frames that contain it and its predicted position;
the observation request (AOR) pointed at the object is selected; IRSA's SIA v2
service lists that request's basic calibrated frames (BCDs), which are downloaded
from the Spitzer Heritage Archive. Each frame is cut out at the asteroid's position
interpolated to the frame's mid-exposure time, and the cutouts are shown as one
frame, a stack aligned on the sky and a stack aligned on the asteroid.

Usage: python spitzer_images.py --obj 208023 "1999 AQ10" --obj ... --begin 2015-02-01 --end 2016-09-30
                                --info info.json --cache DIR --out fig.png
"""
import argparse, os, json, re, time
import numpy as np, pandas as pd, requests
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.time import Time
import warnings
warnings.simplefilter('ignore', FITSFixedWarning)
from neowise_images import cut, stretch, snr

MOST = 'https://irsa.ipac.caltech.edu/cgi-bin/MOST/nph-most'
SIA = 'https://irsa.ipac.caltech.edu/SIA'
HALF = 20                       # IRAC pixels are 1.2" -> 41 px = 49"


def table(text):
    L = text.splitlines()
    h = [l for l in L if l.startswith('|')]
    if not h:
        return pd.DataFrame()
    pos = [i for i, c in enumerate(h[0]) if c == '|']
    cols = [h[0][p + 1:q].strip() for p, q in zip(pos[:-1], pos[1:])]
    return pd.DataFrame([[l[p:q].strip() for p, q in zip(pos[:-1], pos[1:])] for l in L if l.strip() and l[0] not in '\\|'],
                        columns=cols)


def most(obj, begin, end, cache):
    f = os.path.join(cache, f"most_spitzer_{obj.replace(' ', '_')}.txt")
    if not os.path.exists(f):
        r = requests.get(MOST, params=dict(catalog='spitzer_bcd', input_type='name_input', obj_name=obj, obj_type='Asteroid',
                                           output_mode='Brief', obs_begin=begin, obs_end=end), timeout=3000)
        r.raise_for_status(); open(f, 'w').write(r.text)
    d = table(open(f).read())
    if d.empty:
        return d
    for c in ['ra_obj', 'dec_obj', 'sun_dist', 'geo_dist', 'dist_ctr', 'phase', 'vmag', 'exposuretime']:
        d[c] = d[c].astype(float)
    d['mjd'] = Time(list(d.time.str.replace(' ', 'T'))).mjd
    return d[d.wavelength.str.contains('4.5')]


def bcd_urls(req, ra, dec, t0, t1, cache):
    f = os.path.join(cache, f'sia_{req}.csv')
    if not os.path.exists(f):
        r = requests.get(SIA, params={'POS': f'CIRCLE {ra} {dec} 0.01', 'TIME': f'{t0} {t1}', 'RESPONSEFORMAT': 'CSV'},
                         timeout=600)
        r.raise_for_status(); open(f, 'w').write(r.text)
    urls = sorted(set(re.findall(r'https://[^,\s"]*_bcd\.fits', open(f).read())))
    return [u for u in urls if f'/r{req}/ch2/' in u]


def get(url, cache):
    f = os.path.join(cache, os.path.basename(url))
    for attempt in range(4):
        if os.path.exists(f):
            break
        try:
            r = requests.get(url, timeout=300); r.raise_for_status(); open(f, 'wb').write(r.content)
        except requests.RequestException as e:
            print('retry', os.path.basename(url), e.__class__.__name__); time.sleep(5 * (attempt + 1))
    if not os.path.exists(f):
        raise RuntimeError(f'could not download {url}')
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', nargs=2, action='append', required=True, metavar=('NAME_OR_NUM', 'LABEL'))
    ap.add_argument('--begin', required=True); ap.add_argument('--end', required=True)
    ap.add_argument('--info'); ap.add_argument('--min-exp', type=float, default=5.0)
    ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
    info = json.load(open(a.info)) if a.info else {}
    res = []
    for obj, lab in a.obj:
        d = most(obj, a.begin, a.end, a.cache)
        if d.empty:
            print(lab, 'no Spitzer frames'); continue
        req = d.groupby('reqkey').dist_ctr.median().idxmin()            # request pointed at the object
        v = d[d.reqkey == req].sort_values('mjd')
        urls = bcd_urls(req, v.ra_obj.median(), v.dec_obj.median(), v.mjd.min() - 0.05, v.mjd.max() + 0.05, a.cache)
        frames = []
        for u in urls:
            with fits.open(get(u, a.cache)) as h:
                hd = h[0].header; img = h[0].data.astype(float)
            if hd.get('EXPTIME', 0) < a.min_exp:
                continue
            t = float(hd['MJD_OBS']) + 0.5 * float(hd['EXPTIME']) / 86400
            frames.append((t, img, WCS(hd), np.interp(t, v.mjd, v.ra_obj), np.interp(t, v.mjd, v.dec_obj)))
        if not frames:
            print(lab, 'no usable frames'); continue
        frames.sort(key=lambda f: f[0])
        tm = np.median([f[0] for f in frames])
        _, _, _, ra_ref, dec_ref = min(frames, key=lambda f: abs(f[0] - tm))   # same field as the single frame
        cuts, sky, times = [], [], []
        for t, img, w, ra, dec in frames:
            c = cut(img, w, ra, dec)
            if np.isfinite(c).mean() < 0.8:
                continue
            cuts.append(c); sky.append(cut(img, w, ra_ref, dec_ref)); times.append(t)
        if not cuts:
            print(lab, 'no usable frames'); continue
        st = np.nanmedian(np.array(cuts), axis=0)
        mid = int(np.argmin(np.abs(np.array(times) - np.median(times))))
        r0 = v.iloc[len(v) // 2]
        row = dict(label=lab, req=req, date=r0.time[:10], n=len(cuts), r=r0.sun_dist, phase=r0.phase,
                   single=cuts[mid], sky=np.nanmedian(np.array(sky), axis=0), stack=st, snr=snr(st),
                   dt=(max(times) - min(times)) * 24)
        print(f"{lab}: AOR {req} {row['date']} frames={row['n']} span={row['dt']:.1f} h r={row['r']:.2f} au "
              f"phase={row['phase']:.0f} S/N={row['snr']:.1f}")
        res.append(row)
    cols = [('single', 'IRAC 4.5 µm, one frame'), ('sky', 'stack on sky'), ('stack', 'stack on asteroid')]
    fig, axs = plt.subplots(len(res), len(cols), figsize=(5.6, 1.85 * len(res)), squeeze=False)
    for i, r in enumerate(res):
        for j, (k, t) in enumerate(cols):
            ax = axs[i, j]
            ax.imshow(stretch(r[k]), cmap='gray', origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if k != 'sky':
                ax.add_patch(plt.Circle((HALF, HALF), 3.5, fill=False, color='#E69F00', lw=1.0))
            if i == 0:
                ax.set_title(t, fontsize=7)
        axs[i, 0].set_ylabel(f"{r['label']}\n{info.get(r['label'], '')}\n{r['date']}, {r['n']} frames\n"
                             f"r {r['r']:.2f} au, phase {r['phase']:.0f}°", fontsize=6.5, rotation=0,
                             ha='right', va='center', labelpad=4)
    fig.tight_layout(w_pad=0.3, h_pad=0.6); fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
