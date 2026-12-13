"""Real ZTF image cutouts of near-Earth asteroids from the Fink broker.

For each asteroid (number or designation) this finds the same-night g and r
detections closest in time (within --max-dt days, default 0.05 d = 72 min;
the pair used for the pair colour), downloads the 63x63-pixel science,
reference (template) and difference cutouts of both alerts, and plots them
in one figure: one row per exposure, one column per image type.

Usage:
  python fink_cutouts.py --obj 363305 "2002 NV16" --obj 524530 "2002 XC91" \
      --cache DIR --out figure.png
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

API = 'https://api.ztf.fink-portal.org/api/v1'
KINDS = [('Science', 'science'), ('Template', 'reference'), ('Difference', 'difference')]
BAND = {1: 'g', 2: 'r'}


def post(endpoint, payload, cache):
    key = os.path.join(cache, endpoint + '_' + '_'.join(str(v) for v in payload.values()).replace(' ', '') + '.json')
    if os.path.exists(key):
        return json.load(open(key))
    r = requests.post(f'{API}/{endpoint}', json=payload, timeout=120)
    r.raise_for_status()
    out = r.json()
    json.dump(out, open(key, 'w'))
    return out


def best_pair(num, cache, max_dt):
    cols = 'i:objectId,i:candid,i:jd,i:fid,i:magpsf,i:sigmapsf'
    df = pd.DataFrame(post('sso', {'n_or_d': num, 'columns': cols, 'output-format': 'json'}, cache))
    df = df.drop_duplicates('i:candid').sort_values('i:jd')
    g, r = df[df['i:fid'] == 1], df[df['i:fid'] == 2]
    best = None
    for _, a in g.iterrows():
        dt = (r['i:jd'] - a['i:jd']).abs()
        if not len(dt) or dt.min() > max_dt:
            continue
        b = r.loc[dt.idxmin()]
        score = a['i:sigmapsf'] ** 2 + b['i:sigmapsf'] ** 2      # most precise pair
        if best is None or score < best[0]:
            best = (score, a, b)
    if best is None:
        raise SystemExit(f'{num}: no g-r pair within {max_dt} d')
    return best[1], best[2], len(df)


def cutout(det, kind, cache):
    d = post('cutouts', {'objectId': det['i:objectId'], 'candid': str(det['i:candid']), 'kind': kind,
                         'output-format': 'array'}, cache)
    return np.array(d[f'b:cutout{kind}_stampData'], float)


def stretch(img, diff=False):
    v = img[np.isfinite(img)]
    if diff:
        m = np.percentile(np.abs(v), 99.5)
        return img, -m, m
    med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med))
    return img, med - 2.5 * mad, med + 12 * mad          # background-referenced stretch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj', nargs=2, action='append', metavar=('NUMBER', 'LABEL'), required=True)
    ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--max-dt', type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    rows = []
    for num, label in a.obj:
        g, r, n = best_pair(num, a.cache, a.max_dt)
        dt = abs(r['i:jd'] - g['i:jd']) * 24 * 60
        print(f'{label}: {n} ZTF detections; pair {g["i:objectId"]} (g {g["i:magpsf"]:.2f}±{g["i:sigmapsf"]:.2f}) '
              f'+ {r["i:objectId"]} (r {r["i:magpsf"]:.2f}±{r["i:sigmapsf"]:.2f}), dt = {dt:.0f} min, '
              f'g-r(ZTF) = {g["i:magpsf"] - r["i:magpsf"]:.2f}')
        for det in (g, r):
            rows.append((label, det, dt))
    plt.rcParams.update({'font.size': 8})
    fig, ax = plt.subplots(len(rows), 3, figsize=(5.4, 1.85 * len(rows)))
    for i, (label, det, dt) in enumerate(rows):
        date = pd.to_datetime(det['i:jd'] - 2440587.5, unit='D').strftime('%Y-%m-%d %H:%M UT')
        for j, (kind, name) in enumerate(KINDS):
            img, lo, hi = stretch(cutout(det, kind, a.cache), diff=(kind == 'Difference'))
            ax[i, j].imshow(img, origin='lower', cmap='gray' if kind != 'Difference' else 'RdBu_r',
                            vmin=lo, vmax=hi, interpolation='nearest')
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if kind != 'Template':
                ax[i, j].plot([31], [31], marker='o', ms=16, mfc='none', mec='#E69F00', mew=0.9)
            if i == 0:
                ax[i, j].set_title(name)
        ax[i, 0].set_ylabel(f'{label}\nZTF-{BAND[int(det["i:fid"])]}  {det["i:magpsf"]:.2f}\n{date}', fontsize=7)
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    fig.savefig(a.out, dpi=300, bbox_inches='tight')
    print('wrote', a.out)


if __name__ == '__main__':
    sys.exit(main())
