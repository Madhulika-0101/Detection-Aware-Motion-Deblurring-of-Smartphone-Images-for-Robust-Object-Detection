"""Training objective: L1 + lambda_f * FFT-amplitude L1 + lambda_d * detector-feature loss."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import torch  # Import PyTorch core library
import torch.nn as nn  # Import neural network base module
import torch.nn.functional as F  # Import functional L1 loss


class FFTAmplitudeLoss(nn.Module):  # Frequency-domain L1 loss on 2D FFT magnitudes
    """L1 between FFT amplitude spectra (computed in fp32, outside autocast)."""

    def forward(self, pred, target):  # Compute L1 distance between predicted and target FFT amplitudes
        with torch.autocast(device_type=pred.device.type, enabled=False):  # Disable AMP to run FFT safely in fp32
            p = torch.fft.rfft2(pred.float(), norm="ortho")  # Compute orthonormal 2D real FFT of predicted image
            t = torch.fft.rfft2(target.float(), norm="ortho")  # Compute orthonormal 2D real FFT of target image
            pa = torch.sqrt(p.real ** 2 + p.imag ** 2 + 1e-8)  # Compute predicted magnitude spectrum with epsilon
            ta = torch.sqrt(t.real ** 2 + t.imag ** 2 + 1e-8)  # Compute target magnitude spectrum with epsilon
            return F.l1_loss(pa, ta)  # Return mean absolute difference of amplitude spectra


class DetectionFeatureLoss:  # Feature-matching loss using intermediate layers of a frozen YOLOv8n
    """Perceptual-style loss on a *frozen* YOLOv8n.

    Default layers 4, 6, 9 = backbone outputs at strides 8, 16, 32
    (use --det-layers 15 18 21 for the neck features that feed the detect head).
    Gradients flow to the restored image only; detector weights never change.
    Each layer's L1 is divided by the mean |target feature| so lambda_d is scale-free.
    """

    def __init__(self, weights: str = "yolov8n.pt", layers=(4, 6, 9), device="cuda", normalize=True):  # Load frozen YOLO
        from ultralytics import YOLO  # Import Ultralytics YOLO wrapper lazily
        net = YOLO(weights).model.float().eval().to(device)  # Load YOLO model in fp32 eval mode on target device
        for p in net.parameters():  # Iterate over all detector parameters
            p.requires_grad_(False)  # Freeze detector weights so only restored pixels get gradients
        self.net = net  # Store frozen detection network
        self.layers = set(int(i) for i in layers)  # Store set of layer indices to tap for feature loss
        self.last = max(self.layers)  # Find highest layer index needed to stop forward pass early
        self.normalize = normalize  # Flag controlling per-layer target magnitude normalization

    def features(self, x):  # Run YOLO layers up to self.last and collect selected feature maps
        y, feats = [], []  # Track intermediate layer outputs (y) and tapped features (feats)
        for m in self.net.model[: self.last + 1]:  # Iterate through sequential/graph YOLO modules
            if m.f != -1:  # Check if module takes non-sequential skip inputs
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # Gather input tensor(s)
            x = m(x)  # Execute current YOLO layer
            y.append(x)  # Record layer output for potential later skip connections
            if m.i in self.layers:  # Check if this layer is in the target loss set
                feats.append(x)  # Append feature map to loss list
        return feats  # Return list of extracted feature tensors

    def __call__(self, pred, target):  # Compute normalized multi-layer L1 feature distance
        # straight-through clamp: forward value in [0,1] (detector's input range), gradient intact
        pred = pred + (pred.clamp(0, 1) - pred).detach()  # Clamp forward pixels to [0,1] with straight-through grad
        with torch.no_grad():  # Extract sharp target features without building a grad graph
            ft = self.features(target)  # Compute detector features for ground-truth sharp image
        fp = self.features(pred)  # Compute detector features for restored image (with gradients)
        total = 0.0  # Accumulate feature loss across tapped layers
        for a, b in zip(fp, ft):  # Pair predicted and target feature maps per layer
            a, b = a.float(), b.float()  # Cast feature maps to fp32 for stable L1 computation
            d = F.l1_loss(a, b)  # Compute L1 loss between predicted and target features
            if self.normalize:  # Optionally normalize by mean target feature magnitude
                d = d / (b.abs().mean() + 1e-6)  # Scale loss so weights transfer across layers
            total = total + d  # Add layer loss to running total
        return total / len(fp)  # Return average loss across all tapped layers
