"""Fetch per-detection ZTF photometry of asteroids from the Fink broker.

NOT YET RUN: the request to api.fink-portal.org was blocked in the session
that wrote this, so the response fields below follow Fink's documented SSO
API and must be checked against a real response before use.

Output: one parquet row per detection with
  name, jd, fid (1 = ZTF g, 2 = ZTF r), mag, mag_err,
  phase (deg), r_helio (au), delta (au), reduced_mag = mag - 5 log10(r * delta)

These rows are meant to become a second token type for ColourEncoder:
(reduced_mag, mag_err, phase, filter) per detection, so that the set
transformer sees phase-dependent colour directly instead of catalogue colours.

Usage: python fink_fetch.py names.txt out.parquet
"""
import json, sys, time, urllib.request
import numpy as np, pandas as pd

API = 'https://api.fink-portal.org/api/v1/sso'


def fetch(name, retries=3):
    body = json.dumps({'n_or_d': name, 'withEphem': True, 'output-format': 'json'}).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:                                    # network / rate limit
            time.sleep(2 ** k)
    return []


def to_rows(name, recs):
    rows = []
    for d in recs:
        try:
            r, dl = float(d['Dhelio']), float(d['Dobs'])
            m = float(d['i:magpsf'])
            rows.append(dict(name=name, jd=float(d['i:jd']), fid=int(d['i:fid']), mag=m,
                             mag_err=float(d['i:sigmapsf']), phase=float(d['Phase']),
                             r_helio=r, delta=dl, reduced_mag=m - 5 * np.log10(r * dl)))
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def main():
    names = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    rows = []
    for n, name in enumerate(names):
        rows += to_rows(name, fetch(name))
        if n % 100 == 0:
            print(f'{n}/{len(names)} objects, {len(rows)} detections', flush=True)
        time.sleep(0.2)                                           # be polite to the broker
    pd.DataFrame(rows).to_parquet(sys.argv[2])


if __name__ == '__main__':
    main()
