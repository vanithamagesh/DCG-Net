"""Animated GIF and MP4 of a NEO in its Spitzer/IRAC 4.5 um observation (supplementary video).

Uses the same frames as spitzer_images.py (IRSA MOST + SIA + Spitzer Heritage Archive).
Spitzer tracked the asteroid, so in cutouts centred on its predicted position the
asteroid stays inside the circle while background stars stream across the field.

Usage: python make_animation.py --obj 434734 "2006 FX" --label "NEOSurvey D 198 m" \
           --begin 2015-02-01 --end 2016-09-30 --cache DIR --out anim/2006FX   (writes .gif and .mp4)
"""
import argparse, os, subprocess, tempfile
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from PIL import Image
from scipy.ndimage import median_filter
import spitzer_images as SP
import neowise_images as NW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', nargs=2, required=True, metavar=('NAME_OR_NUM', 'TITLE'))
    ap.add_argument('--label', default='')
    ap.add_argument('--begin', required=True); ap.add_argument('--end', required=True)
    ap.add_argument('--half', type=int, default=75, help='cutout half-size in IRAC pixels (1.2")')
    ap.add_argument('--fps', type=float, default=8)
    ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True, help='output path without extension')
    a = ap.parse_args()
    obj, title = a.obj
    d = SP.most(obj, a.begin, a.end, a.cache)
    req = d.groupby('reqkey').dist_ctr.median().idxmin()
    v = d[d.reqkey == req].sort_values('mjd')
    urls = SP.bcd_urls(req, v.ra_obj.median(), v.dec_obj.median(), v.mjd.min() - 0.05, v.mjd.max() + 0.05, a.cache)
    NW.HALF = a.half                                    # cut() reads the cutout size from neowise_images
    frames = []
    for u in urls:
        with fits.open(SP.get(u, a.cache)) as h:
            hd = h[0].header; img = h[0].data.astype(float)
        if hd.get('EXPTIME', 0) < 5:
            continue
        t = float(hd['MJD_OBS']) + 0.5 * float(hd['EXPTIME']) / 86400
        c = NW.cut(img, WCS(hd), np.interp(t, v.mjd, v.ra_obj), np.interp(t, v.mjd, v.dec_obj))
        c = median_filter(np.nan_to_num(c, nan=np.nanmedian(c)), size=2)   # suppress single-pixel cosmic rays
        frames.append((t, c))
    frames.sort(key=lambda f: f[0])
    t0 = frames[0][0]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    tmp = tempfile.mkdtemp()
    pngs = []
    for i, (t, c) in enumerate(frames):
        m = np.median(c); s = 1.4826 * np.median(np.abs(c - m))      # per-frame noise scale
        fig = plt.figure(figsize=(3.6, 3.9), dpi=150)
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.84])
        ax.imshow(np.clip((c - m) / s, -2, 8), cmap='gray', origin='lower', vmin=-2, vmax=8, interpolation='nearest')
        ax.add_patch(plt.Circle((a.half, a.half), 5, fill=False, color='#E69F00', lw=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        bar = 30 / 1.2                                  # 30 arcsec scale bar
        ax.plot([8, 8 + bar], [8, 8], color='w', lw=1.5); ax.text(8 + bar / 2, 13, '30″', color='w', ha='center', fontsize=7)
        iso = Time(t, format='mjd').iso[:19]
        fig.text(0.5, 0.955, f'{title}  ·  Spitzer IRAC 4.5 µm  ·  {a.label}', ha='center', fontsize=7.5)
        fig.text(0.5, 0.895, f'{iso} UT   (+{(t - t0) * 60 * 24:5.1f} min, frame {i + 1}/{len(frames)})',
                 ha='center', fontsize=7, family='monospace')
        p = os.path.join(tmp, f'f{i:04d}.png'); fig.savefig(p); plt.close(fig); pngs.append(p)
    ims = [Image.open(p).convert('P', palette=Image.ADAPTIVE, colors=128) for p in pngs]
    ims[0].save(a.out + '.gif', save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', os.path.join(tmp, 'f%04d.png'),
                    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                    a.out + '.mp4'], check=True)
    print(f"wrote {a.out}.gif and {a.out}.mp4: {len(frames)} frames over {(frames[-1][0] - t0) * 24:.1f} h")


if __name__ == '__main__':
    main()
