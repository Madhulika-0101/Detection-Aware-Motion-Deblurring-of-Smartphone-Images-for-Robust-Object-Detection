"""Random-crop paired dataset (one image decode -> several crops)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for random crop coordinates and array flipping
import torch  # Import PyTorch for tensor conversion and stacking
from torch.utils.data import Dataset  # Import PyTorch Dataset base class

from .utils import read_rgb  # Import helper to load RGB images from disk


def worker_init(_):  # Initialize each DataLoader worker process
    import cv2  # Import OpenCV inside worker
    cv2.setNumThreads(0)  # Disable OpenCV multithreading to prevent worker thread contention


class PairCropDataset(Dataset):  # Dataset yielding K paired random crops per image pair
    def __init__(self, items, crop=256, crops_per_image=2):  # Store item list, crop size, and crops per image
        self.items, self.crop, self.k = items, crop, crops_per_image  # Save dataset configuration attributes

    def __len__(self):  # Return number of blurred/sharp image pairs
        return len(self.items)  # Count items in the dataset

    def __getitem__(self, i):  # Load pair i and sample K augmented random crops
        it = self.items[i]  # Fetch metadata dictionary for image pair i
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])  # Read paired blurred and sharp RGB images
        h, w = b.shape[:2]  # Extract image height and width
        c = self.crop  # Alias target square crop size
        if h < c or w < c:  # tiny image: pad
            ph, pw = max(c - h, 0), max(c - w, 0)  # Compute height and width padding needed
            b = np.pad(b, ((0, ph), (0, pw), (0, 0)), mode="reflect")  # Reflect-pad blurred image to at least c x c
            s = np.pad(s, ((0, ph), (0, pw), (0, 0)), mode="reflect")  # Reflect-pad sharp image identically
            h, w = b.shape[:2]  # Update dimensions after padding
        bs, ss = [], []  # Initialize lists for blurred and sharp crop tensors
        for _ in range(self.k):  # Sample k random crops from the decoded image pair
            y, x = np.random.randint(0, h - c + 1), np.random.randint(0, w - c + 1)  # Pick random top-left crop corner
            pb, ps = b[y:y + c, x:x + c], s[y:y + c, x:x + c]  # Slice matching c x c patches
            if np.random.rand() < 0.5:  # Randomly apply horizontal flip with 50% probability
                pb, ps = pb[:, ::-1], ps[:, ::-1]  # Flip both patches left-right
            if np.random.rand() < 0.5:  # Randomly apply vertical flip with 50% probability
                pb, ps = pb[::-1], ps[::-1]  # Flip both patches top-bottom
            bs.append(torch.from_numpy(np.ascontiguousarray(pb)).permute(2, 0, 1))  # Convert blurred patch to [3,c,c] tensor
            ss.append(torch.from_numpy(np.ascontiguousarray(ps)).permute(2, 0, 1))  # Convert sharp patch to [3,c,c] tensor
        return torch.stack(bs), torch.stack(ss)  # uint8 [K,3,c,c]


def collate_crops(batch):  # Flatten per-image crop stacks into a single batch tensor
    b = torch.cat([x[0] for x in batch], 0)  # Concatenate blurred crops along batch dimension
    s = torch.cat([x[1] for x in batch], 0)  # Concatenate sharp crops along batch dimension
    return b, s  # Return paired batch tensors [B*K, 3, c, c]
