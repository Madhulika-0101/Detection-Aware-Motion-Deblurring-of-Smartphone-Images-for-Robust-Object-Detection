"""Classical (non-learned) sharpening baselines."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import cv2  # Import OpenCV for Gaussian blur, line drawing, and border reflection
import numpy as np  # Import NumPy for array operations and PSF normalization


def unsharp_mask(img_u8: np.ndarray, sigma: float = 2.0, amount: float = 1.5) -> np.ndarray:  # Sharpen via unsharp masking
    blur = cv2.GaussianBlur(img_u8, (0, 0), sigma)  # Compute Gaussian-blurred low-pass version of image
    return cv2.addWeighted(img_u8, 1.0 + amount, blur, -amount, 0)  # Return original + amount * (original - blur)


def motion_psf(length: int = 9, angle_deg: float = 0.0) -> np.ndarray:  # Build a 2D linear motion-blur kernel (PSF)
    k = np.zeros((length, length), np.float32)  # Allocate square float32 kernel initialized to zero
    c = length // 2  # Compute center pixel coordinate
    dx, dy = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))  # Compute unit direction vector from angle
    p1 = (int(round(c - dx * c)), int(round(c - dy * c)))  # Compute line segment start endpoint
    p2 = (int(round(c + dx * c)), int(round(c + dy * c)))  # Compute line segment end endpoint
    cv2.line(k, p1, p2, 1.0, 1)  # Draw 1-pixel wide line of ones across kernel
    return k / k.sum()  # Normalize PSF so weights sum to 1


def wiener_deblur(img_u8: np.ndarray, length: int = 9, angle_deg: float = 0.0, balance: float = 0.05) -> np.ndarray:  # Deblur using Wiener filter
    """Wiener deconvolution with ONE fixed horizontal motion kernel (cannot adapt to the image)."""
    from skimage import restoration  # Import scikit-image restoration module lazily
    psf = motion_psf(length, angle_deg)  # Generate fixed linear motion point spread function
    img = img_u8.astype(np.float32) / 255.0  # Convert uint8 image to float32 in [0, 1]
    pad = length * 2  # Choose border padding width to reduce ringing artifacts
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)  # Reflect-pad all four image borders
    chans = [restoration.wiener(padded[..., c], psf, balance, clip=False) for c in range(3)]  # Deconvolve R, G, B channels independently
    out = np.stack(chans, -1)[pad:-pad, pad:-pad]  # Recombine channels and crop away border padding
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)  # Clip to [0, 1], round, and convert to uint8
