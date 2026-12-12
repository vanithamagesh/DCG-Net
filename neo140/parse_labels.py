"""Parse independent infrared diameter tables into one CSV.

  --neowise  PDS neowise_neos.csv (+ neowise_neos.xml label in the same folder)
  --t10      pdftotext -layout of Trilling et al. 2010 (ExploreNEOs I), Table 1
  --t16      LaTeX source of Trilling et al. 2016 (NEOSurvey 1, arXiv:1608.03673), Table 1

Output CSV columns: qkey, source, D_m, D_lo_m, D_hi_m, H_used
qkey = asteroid number if numbered, else provisional designation with a space.
NEOWISE rows are combined per object (inverse-variance mean of log D over fits
in which the diameter was fitted).
"""
import argparse, re
import numpy as np, pandas as pd

def neowise(path):
    lab = open(path.replace('.csv', '.xml')).read()
    names = re.findall(r'<Field_Delimited>.*?<name>(.*?)</name>', lab, re.S)
    d = pd.read_csv(path, header=None, names=names, skipinitialspace=True, dtype=str)
    d = d.apply(lambda c: c.str.strip())
    num = pd.to_numeric(d['Asteroid_Number'], errors='coerce')
    d['qkey'] = np.where(num.notna() & (num > 0), num.fillna(0).astype('int64').astype(str), d['Prov_desig'])
    for c in ['Diameter', 'Diameter_err', 'Absolute_mag']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    d = d[d['Fit_code'].str.startswith('D') & (d['Diameter'] > 0)]
    d['ld'] = np.log10(d['Diameter'] * 1000)
    d['sld'] = (d['Diameter_err'].where(d['Diameter_err'] > 0) / d['Diameter'] / np.log(10)).fillna(0.1 / np.log(10))
    d['sld'] = d['sld'].clip(lower=0.1 / np.log(10))               # 10% floor
    rows = []
    for k, g in d.groupby('qkey'):
        w = 1 / g['sld'] ** 2
        ld = (w * g['ld']).sum() / w.sum(); s = max(g['sld'].min(), w.sum() ** -0.5)
        rows.append(dict(qkey=k, source='NEOWISE_PDS', D_m=10 ** ld, D_lo_m=10 ** (ld - s), D_hi_m=10 ** (ld + s),
                         H_used=g['Absolute_mag'].iloc[0], n_fits=len(g)))
    return pd.DataFrame(rows)

def trilling10(path):
    rows = []
    pat = re.compile(r'^\s*(?P<name>\S.*?)\s{2,}(?P<pid>\d{5}|IWIC)\s+(?:\d{8}|IWIC)\s+\d{4} \w{3} \d{2}T[\d:]+\s+'
                     r'[\d.]+ ± [\d.]+\s+[\d.]+ ± [\d.]+\s+(?P<r>[\d.]+)\s+(?P<d>[\d.]+)\s+(?P<ph>[\d.]+)\s+'
                     r'(?P<pv>[\d.]+)\s+(?P<D>[\d.]+)\s+(?P<eta>[\d.]+)\s+(?P<H>[\d.]+)')
    for line in open(path):
        m = pat.match(line)
        if not m:
            continue
        name = m['name'].strip()
        parts = name.split()
        qkey = parts[0] if parts[0].isdigit() else ' '.join(parts[:2])
        D = float(m['D']) * 1000
        # ExploreNEOs quotes ~20% diameter uncertainty (systematic); use it for every object
        rows.append(dict(qkey=qkey, source='Spitzer_Trilling2010', D_m=D, D_lo_m=D / 1.2, D_hi_m=D * 1.2,
                         H_used=float(m['H']), pid=m['pid']))
    t = pd.DataFrame(rows)
    # objects observed twice (program + IWIC): geometric mean
    return (t.groupby('qkey').agg(source=('source', 'first'), D_m=('D_m', lambda x: float(np.exp(np.log(x).mean()))),
                                  H_used=('H_used', 'first')).reset_index()
             .assign(D_lo_m=lambda x: x.D_m / 1.2, D_hi_m=lambda x: x.D_m * 1.2))

def trilling16(path):
    rows = []
    for line in open(path):
        if '&' not in line or '\\\\' not in line:
            continue
        c = [x.strip() for x in line.split('\\\\')[0].split('&')]
        if len(c) < 12:
            continue
        m = re.match(r'([\d.]+)\s*\(-([\d.]+)/\+([\d.]+)\)', c[8])
        if not m:
            continue
        name = c[0]
        pm = re.match(r'^(\d+)\s*\(', name)
        qkey = pm.group(1) if pm else re.sub(r'[()]', '', name).strip()
        D, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
        rows.append(dict(qkey=qkey, source='Spitzer_Trilling2016', D_m=D, D_lo_m=D - lo, D_hi_m=D + hi,
                         H_used=float(c[4])))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--neowise'); ap.add_argument('--t10'); ap.add_argument('--t16'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    parts = []
    if a.neowise: parts.append(neowise(a.neowise))
    if a.t10: parts.append(trilling10(a.t10))
    if a.t16: parts.append(trilling16(a.t16))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(a.out, index=False)
    print(out.groupby('source').agg(n=('qkey', 'size'), D_med=('D_m', 'median'),
                                    n_100_200=('D_m', lambda x: ((x >= 100) & (x <= 200)).sum())).to_string())
