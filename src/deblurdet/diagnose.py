"""Diagnose WHY blurred->sharp L1 cannot be reduced (data-level checks, no training needed).

Looks at the training pairs and reports
  * how the blurred-vs-sharp difference is distributed over 64x64 patches
    (is the difference only where things move, or spread over the whole frame?)
  * how much of the total L1 comes from patches that are almost static
  * global shift (phase correlation) and mean colour/brightness offset between the two images
  * high-frequency noise level of each image inside the static patches
Writes results/diagnose/pairs.png and results/diagnose/diagnose.json.
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for patch statistics and array math

from . import config  # Import config to locate results/diagnose directory
from .utils import load_items, read_rgb, save_json  # Import manifest, image reader, and JSON saver


def add_args(p):  # Register CLI flags for dataset pair diagnostics
    p.add_argument("--split", default="train")  # Dataset split to inspect
    p.add_argument("--n", type=int, default=60, help="number of pairs to inspect")  # Number of random pairs to sample
    p.add_argument("--patch", type=int, default=64)  # Square patch size for local L1 analysis
    p.add_argument("--seed", type=int, default=0)  # Random seed for sampling pairs


def _hp_sigma(gray, mask):  # Estimate high-frequency noise std via MAD of Difference-of-Gaussians on masked pixels
    import cv2  # Import OpenCV lazily
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)  # Subtract sigma=1 Gaussian blur to isolate high-frequency noise
    v = hp[mask]  # Extract high-pass values inside static-region mask
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")  # Return robust MAD sigma


def run(args):  # Compute alignment, color offset, noise, and patch-L1 statistics on image pairs
    import cv2  # Import OpenCV for grayscale conversion and phase correlation
    import matplotlib  # Import matplotlib for diagnostic figure plotting
    matplotlib.use("Agg")  # Use non-interactive Agg backend for headless rendering
    import matplotlib.pyplot as plt  # Import pyplot interface

    items = load_items(args.split)  # Load dataset items for requested split
    rng = np.random.default_rng(args.seed)  # Create seeded random generator
    pick = [items[i] for i in sorted(rng.choice(len(items), size=min(args.n, len(items)), replace=False))]  # Sample n pairs
    P = args.patch  # Alias patch size
    all_patch, shifts, resp, offs, sig_b, sig_s, sharp_ratio, share_low = [], [], [], [], [], [], [], []  # Metric accumulators
    vis = []  # Store first 4 image pairs for visual diagnostic plot
    for it in pick:  # Inspect each sampled blurred/sharp pair
        b, s = read_rgb(it["blur"]), read_rgb(it["sharp"])  # Load blurred and sharp RGB frames
        d = np.abs(b.astype(np.float32) - s.astype(np.float32)).mean(2) / 255.0  # Per-pixel normalized L1 difference map
        h, w = (d.shape[0] // P) * P, (d.shape[1] // P) * P  # Crop dimensions to multiples of patch size P
        pl = d[:h, :w].reshape(h // P, P, w // P, P).mean((1, 3))  # Compute mean L1 per P x P patch
        all_patch.append(pl.ravel())  # Collect flattened patch L1 values
        share_low.append(float(pl[pl < 0.02].sum() / max(pl.sum(), 1e-9)))  # Fraction of total L1 from low-diff patches
        gb, gs = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (b, s))  # Convert pair to float32 grayscale
        (dx, dy), r = cv2.phaseCorrelate(gb, gs)  # Estimate sub-pixel global translation and correlation response
        shifts.append((dx, dy))  # Record estimated (dx, dy) shift
        resp.append(r)  # Record phase correlation confidence
        offs.append(b.reshape(-1, 3).mean(0) - s.reshape(-1, 3).mean(0))  # Compute mean RGB color/brightness offset
        static = np.kron(pl <= np.quantile(pl, 0.3), np.ones((P, P), bool))  # Mask bottom 30% lowest-diff patches as static
        m = np.zeros(d.shape, bool)  # Allocate full-frame boolean mask
        m[:h, :w] = static  # Place static-patch mask into cropped region
        sig_b.append(_hp_sigma(gb, m))  # Estimate high-freq noise sigma on blurred static patches
        sig_s.append(_hp_sigma(gs, m))  # Estimate high-freq noise sigma on sharp static patches
        lap = lambda g: float(cv2.Laplacian(g, cv2.CV_32F).var())  # noqa: E731 - helper for Laplacian sharpness variance
        sharp_ratio.append(lap(gs) / max(lap(gb), 1e-9))  # Compute sharp-to-blurred Laplacian variance ratio
        if len(vis) < 4:  # Save up to 4 examples for visualization
            vis.append((b, s, d))  # Store blurred, sharp, and L1 diff map

    patch = np.concatenate(all_patch)  # Concatenate patch L1 scores across all sampled pairs
    pct = np.percentile(patch, [5, 25, 50, 75, 95])  # Compute 5/25/50/75/95th percentiles of patch L1
    shifts = np.array(shifts)  # Convert shift list to [N, 2] array
    out = {  # Assemble diagnostic summary dictionary
        "pairs": len(pick),  # Number of inspected pairs
        "patch_L1_percentiles_5_25_50_75_95": [round(float(x), 4) for x in pct],  # Patch L1 distribution percentiles
        "fraction_patches_below_0.01": round(float((patch < 0.01).mean()), 3),  # Fraction of very low L1 patches
        "fraction_patches_below_0.02": round(float((patch < 0.02).mean()), 3),  # Fraction of low L1 patches
        "share_of_total_L1_from_patches_below_0.02": round(float(np.mean(share_low)), 3),  # L1 share from near-static patches
        "mean_abs_shift_px_dx_dy": [round(float(np.abs(shifts[:, 0]).mean()), 3), round(float(np.abs(shifts[:, 1]).mean()), 3)],  # Mean global shift
        "phase_corr_response_mean": round(float(np.mean(resp)), 3),  # Mean phase correlation peak
        "mean_colour_offset_blur_minus_sharp_RGB": [round(float(x), 2) for x in np.mean(offs, 0)],  # Mean RGB offset
        "noise_sigma_static_patches_blurred": round(float(np.nanmean(sig_b)), 3),  # Mean blurred noise sigma
        "noise_sigma_static_patches_sharp": round(float(np.nanmean(sig_s)), 3),  # Mean sharp noise sigma
        "laplacian_variance_ratio_sharp_over_blurred": round(float(np.mean(sharp_ratio)), 3),  # Mean sharpness ratio
    }  # End summary dictionary
    save_json(out, config.results_dir() / "diagnose" / "diagnose.json")  # Write diagnose.json
    print("\n".join(f"{k}: {v}" for k, v in out.items()))  # Print all diagnostic metrics

    med = pct[2]  # Extract median patch L1
    print("\nHow to read this:")  # Print interpretation guide header
    print(f"- median patch L1 = {med:.4f}. If it is >~0.015, even 'static' areas differ between the two images, "  # Explain median L1 floor
          "so L1/PSNR are dominated by something other than motion blur (noise, exposure, misalignment) and the loss cannot go below that floor.")  # Continue explanation
    print("- noise sigma sharp >> blurred (e.g. 2x): the sharp frame is a single noisy frame while the blurred one is an average -> unpredictable noise floor.")  # Explain noise floor
    print("- |shift| >~0.5 px or large colour offset: pairs are not perfectly aligned/exposed -> a network cannot fix this.")  # Explain alignment/exposure floor

    fig, ax = plt.subplots(len(vis), 3, figsize=(12, 2.4 * len(vis)), squeeze=False)  # Create grid for 4 example pairs
    for r, (b, s, d) in enumerate(vis):  # Populate each row with blurred, sharp, and diff heatmap
        for c, (im, t) in enumerate([(b, "blurred"), (s, "sharp"), (None, "|blurred - sharp| (0..0.2)")]):  # Iterate 3 columns
            if im is None:  # Plot L1 difference heatmap in column 3
                ax[r][c].imshow(d, cmap="magma", vmin=0, vmax=0.2)  # Render difference map with magma colormap
            else:  # Plot RGB image in columns 1 and 2
                ax[r][c].imshow(im)  # Display blurred or sharp RGB frame
            ax[r][c].axis("off")  # Hide axis ticks and frame
            ax[r][c].set_title(t if r == 0 else "", fontsize=9)  # Show column title on top row only
    fig.tight_layout()  # Adjust subplot spacing
    fig.savefig(config.results_dir() / "diagnose" / "pairs.png", dpi=110)  # Save diagnostic figure
    print(f"saved {config.results_dir() / 'diagnose'}")  # Print output directory path
