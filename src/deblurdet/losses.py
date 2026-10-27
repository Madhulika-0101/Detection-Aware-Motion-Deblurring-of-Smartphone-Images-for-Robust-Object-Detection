"""Training objective: L1 + lambda_f * FFT-amplitude L1 + lambda_d * detector-feature loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FFTAmplitudeLoss(nn.Module):
    """L1 between FFT amplitude spectra (computed in fp32, outside autocast)."""

    def forward(self, pred, target):
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p = torch.fft.rfft2(pred.float(), norm="ortho")
            t = torch.fft.rfft2(target.float(), norm="ortho")
            pa = torch.sqrt(p.real ** 2 + p.imag ** 2 + 1e-8)
            ta = torch.sqrt(t.real ** 2 + t.imag ** 2 + 1e-8)
            return F.l1_loss(pa, ta)


class DetectionFeatureLoss:
    """Perceptual-style loss on a *frozen* YOLOv8n.

    Default layers 4, 6, 9 = backbone outputs at strides 8, 16, 32
    (use --det-layers 15 18 21 for the neck features that feed the detect head).
    Gradients flow to the restored image only; detector weights never change.
    Each layer's L1 is divided by the mean |target feature| so lambda_d is scale-free.
    """

    def __init__(self, weights: str = "yolov8n.pt", layers=(4, 6, 9), device="cuda", normalize=True):
        from ultralytics import YOLO
        net = YOLO(weights).model.float().eval().to(device)
        for p in net.parameters():
            p.requires_grad_(False)
        self.net = net
        self.layers = set(int(i) for i in layers)
        self.last = max(self.layers)
        self.normalize = normalize

    def features(self, x):
        y, feats = [], []
        for m in self.net.model[: self.last + 1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
            if m.i in self.layers:
                feats.append(x)
        return feats

    def __call__(self, pred, target):
        # straight-through clamp: forward value in [0,1] (detector's input range), gradient intact
        pred = pred + (pred.clamp(0, 1) - pred).detach()
        with torch.no_grad():
            ft = self.features(target)
        fp = self.features(pred)
        total = 0.0
        for a, b in zip(fp, ft):
            a, b = a.float(), b.float()
            d = F.l1_loss(a, b)
            if self.normalize:
                d = d / (b.abs().mean() + 1e-6)
            total = total + d
        return total / len(fp)
