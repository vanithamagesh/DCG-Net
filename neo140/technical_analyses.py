"""Technical analyses for Section 6.12 / 3.6 of the manuscript.

A. Sensitivity of the phase-curve NEO-140 model (phys_full, 3 seeds) to the absolute
   magnitude H: a systematic offset dH or random scatter sigma_H is added to the catalogue H
   wherever the model reads it (the orbit network's H input and the physics layer); the
   independent ZTF phase-curve H_z is left unchanged. Models are re-run, not approximated.
B. Uncertainty budget of the predictive log-diameter distribution: share of the variance
   from albedo (within- and between-component) and from H (catalogue noise, learned
   systematic term, after fusion with H_z where available), compared with the label variance.
C. Residuals (prediction - label) by H range, to test for a catalogue-H bias.
D. Label noise from the thermal model: a numerical NEATM (Harris 1998) at IRAC 4.5 um gives
   the change in fitted diameter per change in the beaming parameter eta, i.e. how a
   phase-angle eta relation with scatter (single-band labels) inflates the label uncertainty.
E. Median residual on the NEOWISE-labelled validation set against the non-NEOWISE test set,
   overall and by H, to separate a label-system offset from a catalogue-H bias.

Usage: python technical_analyses.py SCRATCH OUT.json
"""
import sys, os, json, math
import numpy as np, pandas as pd, torch
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as EV
from model import NEO140
from train import batch, CONFIGS

S, OUT = sys.argv[1], sys.argv[2]
torch.set_num_threads(4)
D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
split = np.array(D['split']); te = np.flatnonzero(split == 'neo_test'); tr = np.flatnonzero(split == 'neo_train')
fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(np.array(D['name'])[te]))
keep = ~fl['exclude'].fillna(False).to_numpy(bool); ph = fl['with_ztf_phys'].fillna(False).to_numpy(bool)
y = D['logD'].numpy()[te].astype(np.float64); s_lab = D['s_logD'].numpy()[te].astype(np.float64)
win = (10 ** D['logD'].numpy()[te] >= 70) & (10 ** D['logD'].numpy()[te] <= 280)
H0 = D['H'].numpy()[te].astype(np.float64)
cfg = CONFIGS['fuse_hz']
models = []
for sd in range(3):
    m = NEO140(D['orb'].shape[1], D['vocab_sizes'], K=cfg['K'], M=cfg['M'], use_colour=True, learn_hsys=True, fuse_hz=True)
    m.load_state_dict(torch.load(f'{S}/runs5/phys_full_s{sd}.pt', weights_only=True)); m.eval(); models.append(m)
b0 = batch(D, torch.tensor(te))


def predict(dH):
    """Ensemble predictive mixture with catalogue H shifted by dH (array or scalar)."""
    b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b0.items()}
    d = torch.as_tensor(np.broadcast_to(dH, te.shape).copy(), dtype=torch.float32)
    b['H'] = b['H'] + d
    b['orb'][:, 5] = b['orb'][:, 5] + d / 4.0
    out = []
    with torch.no_grad():
        for m in models:
            out.append({k: v.numpy().astype(np.float64) for k, v in m.predict(b).items()})
    n = len(out)
    return dict(p140=np.mean([o['p140'] for o in out], 0), logD_mean=np.mean([o['logD_mean'] for o in out], 0),
                lw=np.concatenate([o['lw'] - np.log(n) for o in out], 1),
                muD=np.concatenate([o['muD'] for o in out], 1), sD=np.concatenate([o['sD'] for o in out], 1))


def decide(p, I):
    yy = (y[I] > EV.LOG140); pp = p['p140'][I]; flag = pp > 0.5
    return dict(mean_p140=float(pp.mean()), frac_true=float(yy.mean()),
                recall_p05=float((flag & yy).sum() / max(yy.sum(), 1)), precision_p05=float((flag & yy).sum() / max(flag.sum(), 1)))


R = {}
I_all, I_win = np.flatnonzero(keep), np.flatnonzero(keep & win)
I_fit, I_nofit = np.flatnonzero(keep & ph), np.flatnonzero(keep & ~ph)
base = predict(0.0)
R['check_nll_all'] = float(EV.nll_of({k: v[I_all] for k, v in base.items()}, y[I_all], s_lab[I_all]).mean())
print('reproduced NLL (all):', round(R['check_nll_all'], 4))

# ---- A1 systematic offsets
rows = []
for dH in [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]:
    p = predict(dH)
    r = dict(dH=dH)
    for nm, I in [('all', I_all), ('window', I_win), ('fit', I_fit), ('nofit', I_nofit)]:
        mt = EV.metrics(p, y, s_lab, I)
        r[f'nll_{nm}'] = mt['nll']; r[f'bias_{nm}'] = float(np.median(p['logD_mean'][I] - y[I]))
        if nm == 'window':
            r.update({f'{k}_window': v for k, v in mt.items() if k in ('auc', 'recall_at_fpr10', 'ece_soft')})
            r.update({f'{k}_window': v for k, v in decide(p, I).items()})
    r['dlogD_dH_fit'] = float(np.median(p['logD_mean'][I_fit] - base['logD_mean'][I_fit]) / dH) if dH else None
    r['dlogD_dH_nofit'] = float(np.median(p['logD_mean'][I_nofit] - base['logD_mean'][I_nofit]) / dH) if dH else None
    rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
R['offsets'] = rows

# ---- A2 random scatter
rng = np.random.default_rng(0); sc = []
for sig in [0.1, 0.2, 0.3]:
    acc = []
    for rep in range(20):
        p = predict(rng.normal(0, sig, len(te)))
        mt = EV.metrics(p, y, s_lab, I_win)
        acc.append((mt['auc'], mt['recall_at_fpr10'], EV.metrics(p, y, s_lab, I_all)['nll']))
    a = np.array(acc)
    sc.append(dict(sigma_H=sig, auc_window=float(a[:, 0].mean()), auc_sd=float(a[:, 0].std()),
                   recall10_window=float(a[:, 1].mean()), recall10_sd=float(a[:, 1].std()), nll_all=float(a[:, 2].mean())))
    print(sc[-1])
R['scatter'] = sc

# ---- B uncertainty budget (seed-0 internals for the H term; mixture moments from the ensemble)
m0 = models[0]
with torch.no_grad():
    hs = m0.log_hsys.exp()[b0['is_neo'].long()]
    vH = b0['Herr'] ** 2 + hs ** 2
    vz = b0['Hz_err'] ** 2 + m0.log_sz.exp() ** 2
    has = b0['has_hz'] > 0
    vHf = torch.where(has, 1 / (1 / vH + 1 / vz), vH).numpy().astype(np.float64)
w = np.exp(base['lw']); mu = base['muD']; sd = base['sD']
mean = (w * mu).sum(1); var_tot = (w * (sd ** 2 + mu ** 2)).sum(1) - mean ** 2
var_H = vHf / 25.0
frac_H = var_H / var_tot
ncol = (D['ntok'].numpy()[te] > 0)
bud = {}
for nm, I in [('all', I_all), ('no_colour', np.flatnonzero(keep & ~ncol)), ('colour', np.flatnonzero(keep & ncol)),
              ('ztf_fit', I_fit), ('window', I_win)]:
    bud[nm] = dict(n=int(len(I)), sd_pred_dex=float(np.median(np.sqrt(var_tot[I]))), sd_H_dex=float(np.median(np.sqrt(var_H[I]))),
                   frac_var_H=float(np.median(frac_H[I])), sd_label_dex=float(np.median(s_lab[I])))
bud['train_label_sd_dex'] = float(np.median(D['s_logD'].numpy()[tr]))
bud['hsys_learned'] = m0.log_hsys.exp().detach().numpy().round(4).tolist()
R['budget'] = bud; print(json.dumps(bud, indent=1))

# ---- C residuals by H
res = base['logD_mean'] - y; out = []
for lo, hi in [(0, 18), (18, 20), (20, 21), (21, 22.5), (22.5, 30)]:
    I = np.flatnonzero(keep & (H0 >= lo) & (H0 < hi))
    if len(I) < 10:
        continue
    bs = [np.median(res[rng.choice(I, len(I))]) for _ in range(1000)]
    out.append(dict(H_lo=lo, H_hi=hi, n=int(len(I)), median_resid_dex=float(np.median(res[I])),
                    ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
    print(out[-1])
R['resid_by_H'] = out

# ---- D NEATM sensitivity of diameter to eta at 4.5 um
h, c, k, sig = 6.626e-34, 2.998e8, 1.381e-23, 5.670e-8
def neatm_flux(D_m, pV, eta, r_au=1.1, delta_au=0.3, alpha_deg=55.0, lam=4.5e-6, G=0.15, eps=0.9):
    A = (0.290 + 0.684 * G) * pV
    Tss = ((1 - A) * 1361.0 / (eps * sig * eta * r_au ** 2)) ** 0.25
    th = np.linspace(0, np.pi, 361); ph = np.linspace(-np.pi, np.pi, 721)
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)     # z towards Sun
    a = math.radians(alpha_deg); o = np.array([math.sin(a), 0, math.cos(a)])              # observer direction
    mu_s = np.clip(n[..., 2], 0, None); mu_o = n @ o
    T = Tss * mu_s ** 0.25
    with np.errstate(over='ignore', divide='ignore'):
        B = np.where(T > 0, 2 * h * c ** 2 / lam ** 5 / np.expm1(h * c / (lam * k * np.maximum(T, 1e-3))), 0.0)
    dA = np.sin(TH) * (th[1] - th[0]) * (ph[1] - ph[0])
    I = (B * np.clip(mu_o, 0, None) * (mu_s > 0) * dA).sum()
    R_ = D_m / 2; dlt = delta_au * 1.496e11
    return eps * R_ ** 2 / dlt ** 2 * I

def fit_D(F, pV, eta, alpha_deg=55.0):
    lo, hi = 1.0, 1e5
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if neatm_flux(mid, pV, eta, alpha_deg=alpha_deg) < F else (lo, mid)
    return math.sqrt(lo * hi)

D_true, pV = 150.0, 0.25
th_rows = []
for eta0 in [1.4, 1.8, 2.2]:
    F = neatm_flux(D_true, pV, eta0)
    d_hi = fit_D(F, pV, eta0 * 1.05); d_lo = fit_D(F, pV, eta0 / 1.05)
    slope = math.log(d_hi / d_lo) / (2 * math.log(1.05))
    th_rows.append(dict(eta=eta0, dlnD_dlneta=slope,
                        sd_log10D_for_eta_sd_0p3=slope * (0.3 / eta0) / math.log(10)))
    print(th_rows[-1])
# NEOSurvey eta(alpha) = 0.01 alpha + 0.87 with 1-sigma range -0.3/+0.55 (Trilling et al. 2016, Sect. 3.4)
eta_rows = []
for al in [30.0, 55.0]:
    e0 = 0.01 * al + 0.87
    F = neatm_flux(D_true, pV, e0, alpha_deg=al)
    A = (0.290 + 0.684 * 0.15) * pV
    Tss = ((1 - A) * 1361.0 / (0.9 * sig * e0 * 1.1 ** 2)) ** 0.25
    x = h * c / (4.5e-6 * k * Tss)
    lo = math.log10(fit_D(F, pV, e0 - 0.3, al) / D_true); hi = math.log10(fit_D(F, pV, e0 + 0.55, al) / D_true)
    eta_rows.append(dict(alpha_deg=al, eta=e0, Tss_K=Tss, x_wien=x, x_over_8=x / 8,
                         dlog10D_eta_minus0p3=lo, dlog10D_eta_plus0p55=hi, half_width_dex=(hi - lo) / 2))
    print(eta_rows[-1])
R['neatm'] = dict(neosurvey_eta_interval=eta_rows, assumptions=dict(D_m=D_true, pV=pV, r_au=1.1, delta_au=0.3, alpha_deg=55, lam_um=4.5, eps=0.9, G=0.15),
                  rows=th_rows)

# ---- E validation (NEOWISE labels) against test (non-NEOWISE labels)
va = np.flatnonzero(split == 'neo_val'); bv = batch(D, torch.tensor(va))
with torch.no_grad():
    mv = np.mean([m.predict(bv)['logD_mean'].numpy().astype(np.float64) for m in models], 0)
rv = mv - D['logD'].numpy()[va].astype(np.float64); Hv = D['H'].numpy()[va].astype(np.float64)
def med_ci(r):
    bs = [np.median(r[rng.choice(len(r), len(r))]) for _ in range(1000)]
    return dict(n=int(len(r)), median_resid_dex=float(np.median(r)),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
E_ = dict(val=med_ci(rv), test=med_ci(res[keep]), val_by_H=[])
for lo, hi in [(0, 18), (18, 20), (20, 30)]:
    I = (Hv >= lo) & (Hv < hi)
    E_['val_by_H'].append(dict(H_lo=lo, H_hi=hi, **med_ci(rv[I])))
R['val_vs_test'] = E_; print(json.dumps(E_, indent=1))

json.dump(R, open(OUT, 'w'), indent=1)
print('wrote', OUT)
