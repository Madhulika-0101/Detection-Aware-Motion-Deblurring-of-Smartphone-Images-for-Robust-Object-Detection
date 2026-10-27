"""Plain CNN U-Net baseline (ReLU, max-pool, bilinear up-sampling), residual output."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self, img_channel=3, width=32, depth=3):
        super().__init__()
        self.depth = depth
        chans = [width * 2 ** i for i in range(depth + 1)]
        self.intro = _block(img_channel, chans[0])
        self.enc = nn.ModuleList([_block(chans[i], chans[i + 1]) for i in range(depth)])
        self.dec = nn.ModuleList([_block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chans[0], img_channel, 3, padding=1)
        self.padder = 2 ** depth
        nn.init.zeros_(self.out.weight)  # start as identity (output = input)
        nn.init.zeros_(self.out.bias)

    def forward(self, inp):
        _, _, H, W = inp.shape
        ph = (self.padder - H % self.padder) % self.padder
        pw = (self.padder - W % self.padder) % self.padder
        x0 = F.pad(inp, (0, pw, 0, ph), mode="replicate") if (ph or pw) else inp
        x = self.intro(x0)
        skips = [x]
        for blk in self.enc:
            x = blk(F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()  # bottleneck is x itself
        for blk in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skips.pop()], 1))
        x = self.out(x) + x0
        return x[:, :, :H, :W]
