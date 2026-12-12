"""Fetch per-detection ZTF photometry of asteroids from the Fink broker.

Fink's ZTF API lives at api.ztf.fink-portal.org (the old api.fink-portal.org
host resets connections).  Objects are requested in batches; each batch is
written to its own parquet part so an interrupted run can resume.

Input : a text file with one query designation per line (number for numbered
        asteroids, provisional designation with a space otherwise)
Output: OUTDIR/part_XXXXX.parquet with one row per detection:
  query, jd, fid (1 = ZTF g, 2 = ZTF r), mag, mag_err, phase (deg),
  r_helio (au), delta (au), reduced_mag = mag - 5 log10(r * delta)

Note: ZTF alert association misses many fast-moving NEOs near close approach,
so a missing object usually means no associated alerts, not a failed request.

Usage: python fink_fetch.py names.txt OUTDIR [--batch 20] [--workers 2]
"""
import argparse, json, os, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

API = 'https://api.ztf.fink-portal.org/api/v1/sso'
COLS = 'i:jd,i:fid,i:magpsf,i:sigmapsf,i:ssnamenr'


def norm(s):
    return str(s).replace(' ', '').replace('_', '').upper()


def fetch(names, retries=4):
    body = json.dumps({'n_or_d': ','.join(names), 'withEphem': True, 'columns': COLS,
                       'output-format': 'json'}).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 400:
                # one unknown designation rejects the whole batch: query singly
                if len(names) == 1:
                    return []
                out = []
                for n in names:
                    out += fetch([n], retries) or []
                return out
            print('retry', k, names[0], repr(e)[:120], flush=True)
            time.sleep(5 * 2 ** k)
        except Exception as e:
            print('retry', k, names[0], repr(e)[:120], flush=True)
            time.sleep(5 * 2 ** k)
    return None


def to_frame(names, recs):
    keys = {norm(n): n for n in names}
    rows = []
    for d in recs:
        q = None
        for cand in (d.get('i:ssnamenr'), d.get('sso_number'), d.get('sso_name')):
            if cand is not None and norm(cand) in keys:
                q = keys[norm(cand)]
                break
        if q is None:
            continue
        try:
            r, dl, m = float(d['Dhelio']), float(d['Dobs']), float(d['i:magpsf'])
            rows.append(dict(query=q, jd=float(d['i:jd']), fid=int(d['i:fid']), mag=m,
                             mag_err=float(d['i:sigmapsf']), phase=float(d['Phase']),
                             r_helio=r, delta=dl, reduced_mag=m - 5 * np.log10(r * dl)))
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(rows, columns=['query', 'jd', 'fid', 'mag', 'mag_err', 'phase',
                                       'r_helio', 'delta', 'reduced_mag'])


def job(args):
    k, names, outdir = args
    path = os.path.join(outdir, f'part_{k:05d}.parquet')
    if os.path.exists(path):
        return k, -1
    recs = fetch(names)
    if recs is None:
        return k, None
    df = to_frame(names, recs)
    df.to_parquet(path)
    return k, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names'); ap.add_argument('outdir')
    ap.add_argument('--batch', type=int, default=20); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    names = [l.strip() for l in open(a.names) if l.strip()]
    batches = [(k, names[i:i + a.batch], a.outdir) for k, i in enumerate(range(0, len(names), a.batch))]
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for k, n in ex.map(job, batches):
            done += 1
            print(f'batch {k}: {n} detections  [{done}/{len(batches)}, {time.time()-t0:.0f}s]', flush=True)


if __name__ == '__main__':
    main()
