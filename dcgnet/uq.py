from __future__ import annotations

import numpy as np
import torch
from torch import nn

EPS = 1e-6


def enable_mc_dropout(model):
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train(); n += 1
    if n == 0:
        raise ValueError("model has no dropout layers; build it with DCGNet(p_drop>0) or load_checkpoint(..., p_drop=0.1)")
    return model


def _binary_entropy(p):
    p = p.clamp(EPS, 1 - EPS)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def summarize_samples(samples, keep=0):
    samples = samples.float()
    mean = samples.mean(0)
    ent = _binary_entropy(mean); ale = _binary_entropy(samples).mean(0)
    out = {"mean": mean, "var": samples.var(0, unbiased=False), "entropy": ent, "aleatoric": ale, "mi": (ent - ale).clamp_min(0)}
    out = {k: v.cpu().numpy() for k, v in out.items()}
    if keep:
        out["samples"] = samples[:keep].cpu().numpy()
    return out


def _as_input(x, device):
    if hasattr(x, "x"):
        x = x.x
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
    x = x.float()
    if x.dim() == 3:
        x = x[None]
    return x.to(device)


def _forward_probs(model, xb, device):
    with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
        return torch.sigmoid(model(xb)["logits"].float())[:, 0]


@torch.inference_mode()
def mc_dropout_predict(model, x, T=20, batch=4, device="cpu", keep=0, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    enable_mc_dropout(model)
    x = _as_input(x, device); outs = []
    for i in range(0, T, batch):
        b = min(batch, T - i)
        outs.append(_forward_probs(model, x.expand(b, -1, -1, -1), device))
    model.eval()
    return summarize_samples(torch.cat(outs), keep)


_VIEWS = [(k, f) for k in range(4) for f in (False, True)]


def _view(x, k, f):
    x = torch.rot90(x, k, (-2, -1))
    return torch.flip(x, (-1,)) if f else x


def _unview(p, k, f):
    p = torch.flip(p, (-1,)) if f else p
    return torch.rot90(p, -k, (-2, -1))


@torch.inference_mode()
def mc_tta_predict(model, x, T=16, device="cpu", keep=0, seed=0, jitter=0.1, mc_dropout=False):
    g = torch.Generator().manual_seed(seed)
    if mc_dropout:
        enable_mc_dropout(model)
    else:
        model.eval()
    x = _as_input(x, device); outs = []
    for _ in range(T):
        k, f = _VIEWS[int(torch.randint(len(_VIEWS), (1,), generator=g))]
        a = 1 + jitter * (2 * torch.rand(1, generator=g).item() - 1)
        b = jitter * (2 * torch.rand(1, generator=g).item() - 1)
        xv = (_view(x, k, f) * a + b).clamp(-1, 1)
        outs.append(_unview(_forward_probs(model, xv, device), k, f))
    model.eval()
    return summarize_samples(torch.cat(outs), keep)


@torch.inference_mode()
def ensemble_predict(models, x, device="cpu", keep=0, tta=True):
    from .engine import predict
    from .data import Case
    samples = []
    for m in models:
        m.eval()
        if isinstance(x, Case):
            samples.append(torch.from_numpy(predict(m, x, device, tta=tta)))
        else:
            samples.append(_forward_probs(m, _as_input(x, device), device)[0].cpu())
    return summarize_samples(torch.stack(samples), keep)


def expected_calibration_error(p, y, n_bins=15):
    p = np.asarray(p, np.float64).ravel(); y = np.asarray(y).ravel().astype(np.float64)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(bins, minlength=n_bins)
    conf = np.bincount(bins, p, n_bins); acc = np.bincount(bins, y, n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(acc[nz] - conf[nz])) / len(p))


def brier_score(p, y):
    p = np.asarray(p, np.float64).ravel(); y = np.asarray(y).ravel().astype(np.float64)
    return float(np.mean((p - y) ** 2))


def error_detection_auroc(uncertainty, p, y, threshold=0.5):
    from sklearn.metrics import roc_auc_score
    err = ((np.asarray(p) >= threshold) != (np.asarray(y) > 0)).ravel()
    if err.all() or not err.any():
        return float("nan")
    return float(roc_auc_score(err, np.asarray(uncertainty).ravel()))


def risk_coverage(uncertainty, p, y, threshold=0.5, n=50):
    u = np.asarray(uncertainty).ravel(); err = ((np.asarray(p) >= threshold) != (np.asarray(y) > 0)).ravel()
    order = np.argsort(u, kind="stable"); cum = np.cumsum(err[order]) / np.arange(1, len(u) + 1)
    cov = np.linspace(1 / n, 1, n); idx = np.maximum((cov * len(u)).astype(int) - 1, 0)
    risk = cum[idx]
    return cov, risk, float(np.trapezoid(risk, cov) if hasattr(np, "trapezoid") else np.trapz(risk, cov))
