"""Classical (non-learned) sharpening baselines."""
from __future__ import annotations

import cv2
import numpy as np


def unsharp_mask(img_u8: np.ndarray, sigma: float = 2.0, amount: float = 1.5) -> np.ndarray:
    blur = cv2.GaussianBlur(img_u8, (0, 0), sigma)
    return cv2.addWeighted(img_u8, 1.0 + amount, blur, -amount, 0)


def motion_psf(length: int = 9, angle_deg: float = 0.0) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    c = length // 2
    dx, dy = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
    p1 = (int(round(c - dx * c)), int(round(c - dy * c)))
    p2 = (int(round(c + dx * c)), int(round(c + dy * c)))
    cv2.line(k, p1, p2, 1.0, 1)
    return k / k.sum()


def wiener_deblur(img_u8: np.ndarray, length: int = 9, angle_deg: float = 0.0, balance: float = 0.05) -> np.ndarray:
    """Wiener deconvolution with ONE fixed horizontal motion kernel (cannot adapt to the image)."""
    from skimage import restoration
    psf = motion_psf(length, angle_deg)
    img = img_u8.astype(np.float32) / 255.0
    pad = length * 2
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    chans = [restoration.wiener(padded[..., c], psf, balance, clip=False) for c in range(3)]
    out = np.stack(chans, -1)[pad:-pad, pad:-pad]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
