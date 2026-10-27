"""Random-crop paired dataset (one image decode -> several crops)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import read_rgb


def worker_init(_):
    import cv2
    cv2.setNumThreads(0)


class PairCropDataset(Dataset):
    def __init__(self, items, crop=256, crops_per_image=2):
        self.items, self.crop, self.k = items, crop, crops_per_image

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])
        h, w = b.shape[:2]
        c = self.crop
        if h < c or w < c:  # tiny image: pad
            ph, pw = max(c - h, 0), max(c - w, 0)
            b = np.pad(b, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            s = np.pad(s, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            h, w = b.shape[:2]
        bs, ss = [], []
        for _ in range(self.k):
            y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)
            pb, ps = b[y:y + c, x:x + c], s[y:y + c, x:x + c]
            if np.random.rand() < 0.5:
                pb, ps = pb[:, ::-1], ps[:, ::-1]
            if np.random.rand() < 0.5:
                pb, ps = pb[::-1], ps[::-1]
            bs.append(torch.from_numpy(np.ascontiguousarray(pb)).permute(2, 0, 1))
            ss.append(torch.from_numpy(np.ascontiguousarray(ps)).permute(2, 0, 1))
        return torch.stack(bs), torch.stack(ss)  # uint8 [K,3,c,c]


def collate_crops(batch):
    b = torch.cat([x[0] for x in batch], 0)
    s = torch.cat([x[1] for x in batch], 0)
    return b, s
