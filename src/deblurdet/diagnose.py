"""Diagnose WHY blurred->sharp L1 cannot be reduced (data-level checks, no training needed).

Looks at the training pairs and reports
  * how the blurred-vs-sharp difference is distributed over 64x64 patches
    (is the difference only where things move, or spread over the whole frame?)
  * how much of the total L1 comes from patches that are almost static
  * global shift (phase correlation) and mean colour/brightness offset between the two images
  * high-frequency noise level of each image inside the static patches
Writes results/diagnose/pairs.png and results/diagnose/diagnose.json.
"""
from __future__ import annotations

import numpy as np

from . import config
from .utils import load_items, read_rgb, save_json


def add_args(p):
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=60, help="number of pairs to inspect")
    p.add_argument("--patch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)


def _hp_sigma(gray, mask):
    import cv2
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    v = hp[mask]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def run(args):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = load_items(args.split)
    rng = np.random.default_rng(args.seed)
    pick = [items[i] for i in sorted(rng.choice(len(items), size=min(args.n, len(items)), replace=False))]
    P = args.patch
    all_patch, shifts, resp, offs, sig_b, sig_s, sharp_ratio, share_low = [], [], [], [], [], [], [], []
    vis = []
    for it in pick:
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])
        d = np.abs(b.astype(np.float32) - s.astype(np.float32)).mean(2) / 255.0
        h, w = (d.shape[0] // P) * P, (d.shape[1] // P) * P
        pl = d[:h, :w].reshape(h // P, P, w // P, P).mean((1, 3))
        all_patch.append(pl.ravel())
        share_low.append(float(pl[pl < 0.02].sum() / max(pl.sum(), 1e-9)))
        gb, gs = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (b, s))
        (dx, dy), r = cv2.phaseCorrelate(gb, gs)
        shifts.append((dx, dy))
        resp.append(r)
        offs.append(b.reshape(-1, 3).mean(0) - s.reshape(-1, 3).mean(0))
        static = np.kron(pl <= np.quantile(pl, 0.3), np.ones((P, P), bool))
        m = np.zeros(d.shape, bool)
        m[:h, :w] = static
        sig_b.append(_hp_sigma(gb, m))
        sig_s.append(_hp_sigma(gs, m))
        lap = lambda g: float(cv2.Laplacian(g, cv2.CV_32F).var())  # noqa: E731
        sharp_ratio.append(lap(gs) / max(lap(gb), 1e-9))
        if len(vis) < 4:
            vis.append((b, s, d))

    patch = np.concatenate(all_patch)
    pct = np.percentile(patch, [5, 25, 50, 75, 95])
    shifts = np.array(shifts)
    out = {
        "pairs": len(pick),
        "patch_L1_percentiles_5_25_50_75_95": [round(float(x), 4) for x in pct],
        "fraction_patches_below_0.01": round(float((patch < 0.01).mean()), 3),
        "fraction_patches_below_0.02": round(float((patch < 0.02).mean()), 3),
        "share_of_total_L1_from_patches_below_0.02": round(float(np.mean(share_low)), 3),
        "mean_abs_shift_px_dx_dy": [round(float(np.abs(shifts[:, 0]).mean()), 3), round(float(np.abs(shifts[:, 1]).mean()), 3)],
        "phase_corr_response_mean": round(float(np.mean(resp)), 3),
        "mean_colour_offset_blur_minus_sharp_RGB": [round(float(x), 2) for x in np.mean(offs, 0)],
        "noise_sigma_static_patches_blurred": round(float(np.nanmean(sig_b)), 3),
        "noise_sigma_static_patches_sharp": round(float(np.nanmean(sig_s)), 3),
        "laplacian_variance_ratio_sharp_over_blurred": round(float(np.mean(sharp_ratio)), 3),
    }
    save_json(out, config.results_dir() / "diagnose" / "diagnose.json")
    print("\n".join(f"{k}: {v}" for k, v in out.items()))

    med = pct[2]
    print("\nHow to read this:")
    print(f"- median patch L1 = {med:.4f}. If it is >~0.015, even 'static' areas differ between the two images, "
          "so L1/PSNR are dominated by something other than motion blur (noise, exposure, misalignment) and the loss cannot go below that floor.")
    print("- noise sigma sharp >> blurred (e.g. 2x): the sharp frame is a single noisy frame while the blurred one is an average -> unpredictable noise floor.")
    print("- |shift| >~0.5 px or large colour offset: pairs are not perfectly aligned/exposed -> a network cannot fix this.")

    fig, ax = plt.subplots(len(vis), 3, figsize=(12, 2.4 * len(vis)), squeeze=False)
    for r, (b, s, d) in enumerate(vis):
        for c, (im, t) in enumerate([(b, "blurred"), (s, "sharp"), (None, "|blurred - sharp| (0..0.2)")]):
            if im is None:
                ax[r][c].imshow(d, cmap="magma", vmin=0, vmax=0.2)
            else:
                ax[r][c].imshow(im)
            ax[r][c].axis("off")
            ax[r][c].set_title(t if r == 0 else "", fontsize=9)
    fig.tight_layout()
    fig.savefig(config.results_dir() / "diagnose" / "pairs.png", dpi=110)
    print(f"saved {config.results_dir() / 'diagnose'}")
