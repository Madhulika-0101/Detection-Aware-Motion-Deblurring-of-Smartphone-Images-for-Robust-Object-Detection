"""Tiled / full-image inference with a restoration model."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for array conversion and mean calculation
import torch  # Import PyTorch for tensor inference and autocast


def _window(th, tw, overlap, device):  # Create 2D linear-ramp blending window for seamless tile stitching
    def ramp(n):  # Build 1D trapezoidal weight profile of length n
        w = torch.ones(n, device=device)  # Initialize weights to 1
        o = min(overlap, n // 2)  # Clamp overlap to at most half the tile dimension
        if o > 0:  # Taper both edges linearly when overlap is positive
            r = torch.linspace(0, 1, o + 2, device=device)[1:-1]  # Generate open-interval ramp in (0, 1)
            w[:o] = r  # Apply rising ramp on leading edge
            w[-o:] = r.flip(0)  # Apply falling ramp on trailing edge
        return w  # Return 1D weight vector
    return (ramp(th)[:, None] * ramp(tw)[None, :])[None, None]  # Outer product reshaped to [1,1,th,tw]


def _positions(length, t, stride):  # Compute tile start offsets covering [0, length) completely
    pos = list(range(0, max(length - t, 0) + 1, stride))  # Step across axis by stride
    if pos[-1] + t < length:  # Ensure final tile aligns flush with far border
        pos.append(length - t)  # Append border-aligned final start position
    return pos  # Return list of integer tile start coordinates


@torch.no_grad()  # Disable gradient tracking for inference
def restore_tensor(model, x, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):  # Restore a [1,3,H,W] float tensor
    """x: [1,3,H,W] float in [0,1] on the model's device. Returns same shape, clamped to [0,1]."""
    _, _, H, W = x.shape  # Read spatial height and width of input tensor
    ctx = torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=bool(amp and x.is_cuda))  # Configure AMP context
    if tile <= 0 or (H <= tile and W <= tile):  # Run single-pass inference if tiling disabled or image fits
        with ctx:  # Enter autocast context
            return model(x).float().clamp(0, 1)  # Infer whole tensor and clamp to valid [0,1] range
    th, tw = min(tile, H), min(tile, W)  # Clamp tile dimensions to image size
    ov = min(overlap, th // 2, tw // 2)  # Clamp overlap to half of smallest tile side
    stride_h, stride_w = max(th - ov, 1), max(tw - ov, 1)  # Compute vertical and horizontal tile strides
    acc = torch.zeros(1, 3, H, W, device=x.device)  # Accumulator buffer for weighted tile outputs
    wsum = torch.zeros(1, 1, H, W, device=x.device)  # Accumulator buffer for blending window weights
    win = _window(th, tw, ov, x.device)  # Precompute 2D blending window
    for y0 in _positions(H, th, stride_h):  # Loop over vertical tile origins
        for x0 in _positions(W, tw, stride_w):  # Loop over horizontal tile origins
            patch = x[:, :, y0:y0 + th, x0:x0 + tw]  # Extract input tile patch
            with ctx:  # Enter autocast context
                out = model(patch).float()  # Restore tile and cast output to fp32
            acc[:, :, y0:y0 + th, x0:x0 + tw] += out * win  # Add weighted tile output into accumulator
            wsum[:, :, y0:y0 + th, x0:x0 + tw] += win  # Add window weights into normalization map
    return (acc / wsum).clamp(0, 1)  # Normalize blended pixels and clamp to [0,1]


def restore_image(model, img_u8, device, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):  # Restore uint8 RGB image
    """uint8 HxWx3 RGB -> uint8 HxWx3 RGB. Falls back to smaller tiles on CUDA OOM."""
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255)  # Convert HWC uint8 to NCHW [0,1] tensor
    t = tile  # Start with requested tile size
    while True:  # Retry with smaller tiles if CUDA runs out of memory
        try:  # Attempt tiled tensor restoration
            out = restore_tensor(model, x, t, overlap, amp, amp_dtype)  # Run model inference
            break  # Exit retry loop on success
        except torch.cuda.OutOfMemoryError:  # Catch GPU out-of-memory error
            torch.cuda.empty_cache()  # Release cached CUDA memory blocks
            t = 512 if t <= 0 else t // 2  # Fall back to 512px or halve current tile size
            if t < 128:  # Abort if even 128px tiles exceed VRAM
                raise  # Re-raise OOM error
    out = (out.squeeze(0).permute(1, 2, 0) * 255).round().clamp(0, 255).byte().cpu().numpy()  # Convert restored tensor back to uint8 HWC RGB
    return out  # Return restored uint8 RGB array


def mean_val_psnr(model, items, device, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):  # Compute mean validation PSNR
    """Mean PSNR (uint8-quantised output) over items = [{blur, sharp}, ...]."""
    from .utils import psnr_u8, read_rgb  # Import PSNR metric and image reader lazily
    vals = []  # Store per-image PSNR values
    for it in items:  # Iterate over validation pairs
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])  # Load blurred and ground-truth sharp images
        o = restore_image(model, b, device, tile, overlap, amp, amp_dtype)  # Restore blurred image to uint8
        vals.append(psnr_u8(o, s))  # Compute PSNR against sharp reference
    return float(np.mean(vals))  # Return average PSNR in dB
