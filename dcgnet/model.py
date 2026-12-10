from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def bn(c):
    return nn.BatchNorm2d(c)


class ResBlock(nn.Module):
    def __init__(self, ci, co, d=1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(ci, co, 3, padding=d, dilation=d, bias=False), bn(co), nn.ReLU(inplace=True),
                                  nn.Conv2d(co, co, 3, padding=1, bias=False), bn(co))
        self.short = nn.Sequential(nn.Conv2d(ci, co, 1, bias=False), bn(co)) if ci != co else nn.Identity()

    def forward(self, x):
        return F.relu(self.body(x) + self.short(x))


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c // 4, 3, padding=d, dilation=d, bias=False), bn(c // 4), nn.ReLU(inplace=True))
                                for d in (1, 2, 4, 8)])
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), bn(c))

    def forward(self, x):
        return F.relu(x + self.proj(torch.cat([b(x) for b in self.b], 1)))


class SkipGate(nn.Module):
    def __init__(self, cd, cs):
        super().__init__()
        self.g = nn.Sequential(nn.Conv2d(cd + cs, cs // 2, 1), nn.ReLU(inplace=True), nn.Conv2d(cs // 2, 1, 1), nn.Sigmoid())

    def forward(self, d, s):
        return s * self.g(torch.cat([d, s], 1))


class DCGNet(nn.Module):
    def __init__(self, width=32, in_channels=5, p_drop=0.0):
        super().__init__()
        self.p_drop = float(p_drop)
        c = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.enc = nn.ModuleList([ResBlock(in_channels, c[0])] + [ResBlock(c[i - 1], c[i]) for i in range(1, 5)])
        self.ctx = Context(c[4])
        self.gates = nn.ModuleList([SkipGate(c[i + 1], c[i]) for i in range(4)])
        self.dec = nn.ModuleList([ResBlock(c[i + 1] + c[i], c[i]) for i in range(4)])
        self.head = nn.Conv2d(c[0], 1, 1)
        self.aux = nn.ModuleList([nn.Conv2d(c[i], 1, 1) for i in (1, 2, 3)])
        self.drop = nn.ModuleList([nn.Dropout2d(self.p_drop) if self.p_drop > 0 else nn.Identity() for _ in range(5)])

    def forward(self, x):
        H, W = x.shape[-2:]; ph, pw = (-H) % 16, (-W) % 16
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        s = [self.enc[0](x)]
        for i in range(1, 5):
            s.append(self.enc[i](F.max_pool2d(s[-1], 2)))
        d = self.drop[4](self.ctx(s[4])); outs = {}
        for i in (3, 2, 1, 0):
            d = F.interpolate(d, size=s[i].shape[-2:], mode="bilinear", align_corners=False)
            d = self.dec[i](torch.cat([d, self.gates[i](d, s[i])], 1))
            if i > 0:
                d = self.drop[i](d)
            if i in (1, 2, 3) and self.training:
                outs[f"aux{i}"] = F.interpolate(self.aux[i - 1](d), size=x.shape[-2:], mode="bilinear", align_corners=False)
        outs["logits"] = self.head(d)
        return {k: v[..., :H, :W] for k, v in outs.items()}


def count_parameters(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class PretrainedSeg(nn.Module):
    def __init__(self, arch, in_channels=5, p_drop=0.0, pretrained=True):
        super().__init__()
        import segmentation_models_pytorch as smp
        decoder, encoder = arch.split(":", 1)
        self.arch, self.p_drop = arch, float(p_drop)
        self.net = getattr(smp, decoder)(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=in_channels, classes=1)
        self.net.segmentation_head = nn.Sequential(nn.Dropout2d(self.p_drop) if self.p_drop > 0 else nn.Identity(), self.net.segmentation_head)

    def forward(self, x):
        H, W = x.shape[-2:]; ph, pw = (-H) % 32, (-W) % 32
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return {"logits": self.net(x)[..., :H, :W]}


def build_model(cfg, p_drop=None, pretrained=True):
    p = cfg.get("p_drop", 0.0) if p_drop is None else p_drop
    arch = cfg.get("arch") or "dcgnet"
    if arch == "dcgnet":
        return DCGNet(cfg.get("width", 32), p_drop=p)
    return PretrainedSeg(arch, p_drop=p, pretrained=pretrained)


def load_checkpoint(path, device="cpu", p_drop=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck.get("cfg", {}), p_drop, pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), float(ck.get("threshold", 0.5))
