"""Tiled / full-image inference with a restoration model."""
from __future__ import annotations

import numpy as np
import torch


def _window(th, tw, overlap, device):
    def ramp(n):
        w = torch.ones(n, device=device)
        o = min(overlap, n // 2)
        if o > 0:
            r = torch.linspace(0, 1, o + 2, device=device)[1:-1]
            w[:o] = r
            w[-o:] = r.flip(0)
        return w
    return (ramp(th)[:, None] * ramp(tw)[None, :])[None, None]


def _positions(length, t, stride):
    pos = list(range(0, max(length - t, 0) + 1, stride))
    if pos[-1] + t < length:
        pos.append(length - t)
    return pos


@torch.no_grad()
def restore_tensor(model, x, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):
    """x: [1,3,H,W] float in [0,1] on the model's device. Returns same shape, clamped to [0,1]."""
    _, _, H, W = x.shape
    ctx = torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=bool(amp and x.is_cuda))
    if tile <= 0 or (H <= tile and W <= tile):
        with ctx:
            return model(x).float().clamp(0, 1)
    th, tw = min(tile, H), min(tile, W)
    ov = min(overlap, th // 2, tw // 2)
    stride_h, stride_w = max(th - ov, 1), max(tw - ov, 1)
    acc = torch.zeros(1, 3, H, W, device=x.device)
    wsum = torch.zeros(1, 1, H, W, device=x.device)
    win = _window(th, tw, ov, x.device)
    for y0 in _positions(H, th, stride_h):
        for x0 in _positions(W, tw, stride_w):
            patch = x[:, :, y0:y0 + th, x0:x0 + tw]
            with ctx:
                out = model(patch).float()
            acc[:, :, y0:y0 + th, x0:x0 + tw] += out * win
            wsum[:, :, y0:y0 + th, x0:x0 + tw] += win
    return (acc / wsum).clamp(0, 1)


def restore_image(model, img_u8, device, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):
    """uint8 HxWx3 RGB -> uint8 HxWx3 RGB. Falls back to smaller tiles on CUDA OOM."""
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    t = tile
    while True:
        try:
            out = restore_tensor(model, x, t, overlap, amp, amp_dtype)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            t = 512 if t <= 0 else t // 2
            if t < 128:
                raise
    out = (out.squeeze(0).permute(1, 2, 0) * 255).round().clamp(0, 255).byte().cpu().numpy()
    return out


def mean_val_psnr(model, items, device, tile=512, overlap=32, amp=True, amp_dtype=torch.float16):
    """Mean PSNR (uint8-quantised output) over items = [{blur, sharp}, ...]."""
    from .utils import psnr_u8, read_rgb
    vals = []
    for it in items:
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])
        o = restore_image(model, b, device, tile, overlap, amp, amp_dtype)
        vals.append(psnr_u8(o, s))
    return float(np.mean(vals))
