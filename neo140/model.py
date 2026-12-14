"""Physics-constrained set model for asteroid albedo and the 140 m decision.

Architecture
  1. OrbitPrior      : MLP(orbit, H, dynamical class) -> K-component Gaussian mixture
                       over log10 albedo.  This is the "no colours" prior.
  2. ColourEncoder   : set transformer over individual colour measurements
                       (value, error, colour index, facility, photometric system,
                       technique).  Order-free, handles any number of
                       measurements, learns per-survey offsets via embeddings.
  3. ColourLikelihood: from the pooled set + orbit context -> M-component mixture
                       *likelihood* in log10 albedo.
  4. Bayesian update : prior x likelihood, done analytically (K*M Gaussian
                       products), skipped for objects with no colours.
  5. Physics layer   : log10 D = log10(1329 km) - 0.5 log10 p - H/5, applied to
                       each mixture component, with absolute-magnitude noise
                       sigma_H^2 = Herr^2 + s_sys^2 (s_sys learned, separately for
                       NEOs and non-NEOs).
Loss: errors-in-variables mixture likelihood of the infrared diameter, with
the infrared diameter's own uncertainty added to each component variance.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_C = math.log10(1329e3)          # metres
LOG140 = math.log10(140.0)


def mlp(i, h, o, n=2, drop=0.1):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(drop)]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class MixtureHead(nn.Module):
    """Linear head -> (log weights, means, log sigmas) for a k-component mixture."""
    def __init__(self, d, k, mu_init=(-1.3, -0.6, -0.3), smin=0.02):
        super().__init__()
        self.k, self.smin = k, smin
        self.lin = nn.Linear(d, 3 * k)
        with torch.no_grad():
            self.lin.bias.zero_()
            m = torch.tensor(list(mu_init)[:k] + [-0.8] * max(0, k - len(mu_init)))
            self.lin.bias[k:2 * k] = m
            self.lin.bias[2 * k:] = math.log(0.15)

    def forward(self, h):
        lw, mu, ls = self.lin(h).chunk(3, -1)
        return F.log_softmax(lw, -1), mu, F.softplus(ls) + self.smin


class ColourEncoder(nn.Module):
    def __init__(self, vocab_sizes, d=64, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.num = nn.Linear(3, d)          # value, log10 error, phase angle / 30
        self.emb = nn.ModuleList(nn.Embedding(vocab_sizes[k], d)
                                 for k in ['index', 'facility', 'phot_sys', 'technique'])
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                         activation='gelu', norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)       # pooling-by-attention
        self.pool = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok_num, tok_cat, mask):
        x = self.num(tok_num)
        for j, e in enumerate(self.emb):
            x = x + e(tok_cat[..., j])
        has = mask.any(1)
        m = mask.clone()
        m[~has, 0] = True                       # avoid all-masked rows (output ignored)
        x = self.tf(x, src_key_padding_mask=~m)
        q = self.seed.expand(x.size(0), -1, -1)
        h, _ = self.pool(q, x, x, key_padding_mask=~m)
        return self.norm(h.squeeze(1)), has


class ColourSummary(nn.Module):
    """Ablation of ColourEncoder: fixed per-colour-index summaries instead of a set transformer.

    For each colour index (including the ZTF phase-slope token, which is one token and so
    passes through unchanged) the measurements are reduced to an inverse-variance mean value,
    the combined log10 error, the mean phase / 30, log(1 + count) and a presence flag.  Facility,
    photometric system and technique are discarded, as in averaged-colour regression.  An MLP
    maps the concatenated summaries to the same d-dimensional vector the set transformer gives.
    """
    def __init__(self, vocab_sizes, d=64, drop=0.1):
        super().__init__()
        self.n_idx = vocab_sizes['index']
        self.net = mlp(5 * self.n_idx, d, d, n=2, drop=drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok_num, tok_cat, mask):
        oh = F.one_hot(tok_cat[..., 0].clamp(min=0), self.n_idx).float() * mask[..., None].float()   # B,T,I
        w = 10 ** (-2 * tok_num[..., 1])[..., None] * oh                                            # inverse variance
        sw = w.sum(1).clamp(min=1e-12)
        cnt = oh.sum(1); pres = (cnt > 0).float()
        mean = (w * tok_num[..., 0:1]).sum(1) / sw * pres
        lerr = (-0.5 * torch.log10(sw)) * pres
        ph = (oh * tok_num[..., 2:3]).sum(1) / cnt.clamp(min=1)
        h = self.net(torch.cat([mean, lerr, ph, torch.log1p(cnt), pres], -1))
        return self.norm(h), mask.any(1)


class NEO140(nn.Module):
    def __init__(self, n_orb, vocab_sizes, d=64, K=3, M=2, use_colour=True, learn_hsys=True, fuse_hz=False,
                 colour_encoder='set'):
        super().__init__()
        self.K, self.M, self.use_colour, self.fuse_hz = K, M, use_colour, fuse_hz
        self.orb = mlp(n_orb, d, d)
        self.prior = MixtureHead(d, K)
        if use_colour:
            self.col = (ColourEncoder(vocab_sizes, d) if colour_encoder == 'set'
                        else ColourSummary(vocab_sizes, d))
            self.lik_net = mlp(2 * d, d, d, n=1)
            self.lik = MixtureHead(d, M, mu_init=(-1.2, -0.5), smin=0.03)
        # absolute-magnitude systematic (mag), [non-NEO, NEO]
        self.log_hsys = nn.Parameter(torch.log(torch.tensor([0.15, 0.15])), requires_grad=learn_hsys)
        if fuse_hz:
            # second, independent H from ZTF phase-curve fits: learned offset (band + opposition
            # effect) and learned systematic error; fused with the catalogue H by inverse variance
            self.hz_off = nn.Parameter(torch.tensor(0.0))
            self.log_sz = nn.Parameter(torch.log(torch.tensor(0.3)))

    # ---------------------------------------------------------------
    def albedo_mixture(self, b):
        ho = self.orb(b['orb'])
        lw, mu, s = self.prior(ho)
        if not self.use_colour:
            return lw, mu, s
        hc, has = self.col(b['tok_num'], b['tok_cat'], b['mask'])
        lv, mv, sv = self.lik(self.lik_net(torch.cat([hc, ho], -1)))
        # analytic product of the K-prior and M-likelihood mixtures
        s2p, s2l = (s ** 2)[:, :, None], (sv ** 2)[:, None, :]
        var = 1.0 / (1.0 / s2p + 1.0 / s2l)
        mean = var * (mu[:, :, None] / s2p + mv[:, None, :] / s2l)
        ev = -0.5 * ((mu[:, :, None] - mv[:, None, :]) ** 2 / (s2p + s2l)
                     + torch.log(2 * math.pi * (s2p + s2l)))
        lwp = (lw[:, :, None] + lv[:, None, :] + ev).flatten(1)
        lwp = lwp - torch.logsumexp(lwp, -1, keepdim=True)
        mean, sd = mean.flatten(1), var.sqrt().flatten(1)
        # objects without colours: keep the prior (padded to K*M components)
        KM = self.K * self.M
        pad = lambda t, fill: torch.cat([t, t.new_full((t.size(0), KM - self.K), fill)], 1)
        lw0, mu0, s0 = pad(lw, -1e4), pad(mu, -1.0), pad(s, 1.0)
        h = has[:, None]
        return torch.where(h, lwp, lw0), torch.where(h, mean, mu0), torch.where(h, sd, s0)

    def diameter_mixture(self, b):
        """Mixture over true log10 D (metres), including H noise."""
        lw, mu, s = self.albedo_mixture(b)
        hsys = self.log_hsys.exp()[b['is_neo'].long()]
        vH = b['Herr'] ** 2 + hsys ** 2
        H = b['H']
        if self.fuse_hz and 'Hz' in b:
            vz = b['Hz_err'] ** 2 + self.log_sz.exp() ** 2
            Hz = b['Hz'] + self.hz_off
            has = b['has_hz'] > 0
            Hf = (H / vH + Hz / vz) / (1 / vH + 1 / vz)
            H, vH = torch.where(has, Hf, H), torch.where(has, 1 / (1 / vH + 1 / vz), vH)
        muD = LOG_C - 0.5 * mu - H[:, None] / 5.0
        sD = torch.sqrt((0.5 * s) ** 2 + vH[:, None] / 25.0)
        return lw, muD, sD

    def nll(self, b):
        lw, muD, sD = self.diameter_mixture(b)
        var = sD ** 2 + b['s_logD'][:, None] ** 2               # errors-in-variables
        lp = lw - 0.5 * ((b['logD'][:, None] - muD) ** 2 / var + torch.log(2 * math.pi * var))
        return -torch.logsumexp(lp, -1)

    @torch.no_grad()
    def predict(self, b):
        lw, muD, sD = self.diameter_mixture(b)
        w = lw.exp()
        p140 = (w * 0.5 * (1 + torch.erf((muD - LOG140) / (sD * math.sqrt(2))))).sum(-1)
        mean = (w * muD).sum(-1)
        return dict(p140=p140, logD_mean=mean, lw=lw, muD=muD, sD=sD)
