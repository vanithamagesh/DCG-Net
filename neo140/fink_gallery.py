"""Real ZTF images of test NEOs from the Fink broker (science cutouts, 63 x 63 pixels, ~1 arcmin).

--mode window: one r-band (or g-band) detection for each of up to N test NEOs with
               70 m <= D <= 280 m, annotated with infrared and predicted diameter and P(D > 140 m).
--mode phase:  one object seen at several phase angles, as used for its phase-curve fit.
Usage: python fink_gallery.py --mode window --pred test_predictions.csv --names neo_query_names.csv
                              --cache DIR --out fig.png [--n 12]
       python fink_gallery.py --mode phase --obj 363305 "2002 NV16" --cache DIR --out fig.png [--n 6]
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fink_cutouts import post, cutout, stretch, BAND

COLS = 'i:objectId,i:candid,i:jd,i:fid,i:magpsf,i:sigmapsf'


def detections(num, cache):
    d = pd.DataFrame(post('sso', {'n_or_d': num, 'withEphem': True, 'columns': COLS, 'output-format': 'json'}, cache))
    if not len(d):
        return d
    d = d.drop_duplicates('i:candid').sort_values('i:jd')
    d['date'] = pd.to_datetime(d['i:jd'] - 2440587.5, unit='D').dt.strftime('%Y-%m-%d')
    return d


def panel(ax, det, cache, title, circle=True):
    img, lo, hi = stretch(cutout(det, 'Science', cache))
    ax.imshow(img, cmap='gray', vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
    if circle:
        c = (np.array(img.shape[::-1]) - 1) / 2
        ax.add_patch(plt.Circle(c, 4.5, fill=False, ec='#E69F00', lw=1.1))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=6.8, linespacing=1.15)


def window(a):
    P = pd.read_csv(a.pred); q = pd.read_csv(a.names, dtype={'q': str})
    P = P.merge(q[['name', 'q']], on='name', how='left')
    W = P[(P.D_IR_m >= 70) & (P.D_IR_m <= 280) & ~P.exclude.astype(bool)].copy()
    W['dist'] = np.abs(np.log10(W.D_IR_m / 140))
    rows = []
    for _, r in W.sort_values('dist').iterrows():
        try:
            d = detections(r.q, a.cache)
        except Exception as e:                                   # object unknown to Fink or request failed
            print(f'{r["name"]}: {e}'); continue
        if not len(d):
            continue
        best = d.loc[d['i:sigmapsf'].idxmin()]
        rows.append((r, best, len(d)))
        print(f'{r["name"]}: {len(d)} detections, best {BAND[int(best["i:fid"])]} = {best["i:magpsf"]:.2f}', flush=True)
        if len(rows) == a.n:
            break
    nc = 4; nr = int(np.ceil(len(rows) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 2.45 * nr))
    for ax in np.ravel(axs)[len(rows):]:
        ax.axis('off')
    for ax, (r, det, n) in zip(np.ravel(axs), rows):
        t = (f'{r["name"].replace("_", " ")}\nIR {r.D_IR_m:.0f} m · model {r.neo140_phys_D_median_m:.0f} m\n'
             f'68%: {r.neo140_phys_D_p16_m:.0f}–{r.neo140_phys_D_p84_m:.0f} m · P(>140) {r.neo140_phys_P140:.2f}\n'
             f'ZTF-{BAND[int(det["i:fid"])]} {det["i:magpsf"]:.2f} · {det["date"]}')
        panel(ax, det, a.cache, t)
    fig.tight_layout(h_pad=1.0, w_pad=0.8); fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out, len(rows), 'objects')


def phase(a):
    num, nm = a.obj
    d = detections(num, a.cache)
    d['phase'] = pd.to_numeric(d['Phase'], errors='coerce')
    d = d.dropna(subset=['phase'])
    targets = np.linspace(d.phase.min(), d.phase.max(), a.n)
    pick = []
    for t in targets:                                            # detection closest to each target phase, best S/N among near ones
        c = d[(d.phase - t).abs() <= max(1.0, (d.phase - t).abs().min() + 0.5)]
        b = c.loc[c['i:sigmapsf'].idxmin()]
        if b['i:candid'] not in [p['i:candid'] for p in pick]:
            pick.append(b)
    fig, axs = plt.subplots(1, len(pick), figsize=(1.35 * len(pick), 1.85))
    for ax, det in zip(np.atleast_1d(axs), pick):
        panel(ax, det, a.cache, f'phase {det.phase:.0f}°\nZTF-{BAND[int(det["i:fid"])]} {det["i:magpsf"]:.2f} '
              f'(red. {float(det["i:magpsf_red"]):.2f})\n{det["date"]}')
    fig.suptitle(f'{nm}: apparent magnitude; reduced magnitude (r = Δ = 1 au) in brackets', fontsize=8, y=1.02)
    fig.tight_layout(w_pad=0.2); fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out, [(round(p.phase, 1), round(p['i:magpsf'], 2)) for p in pick])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['window', 'phase'], required=True)
    ap.add_argument('--pred'); ap.add_argument('--names'); ap.add_argument('--obj', nargs=2)
    ap.add_argument('--n', type=int, default=12); ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
    window(a) if a.mode == 'window' else phase(a)


if __name__ == '__main__':
    main()
