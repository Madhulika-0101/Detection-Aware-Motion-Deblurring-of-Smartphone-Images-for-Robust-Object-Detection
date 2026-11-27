"""Phase 2: dataset preparation.

* finds <raw>/blurred and <raw>/groundtruth folders (any depth), pairs files by numeric id
* resizes each pair identically (long side <= --max-side) and stores PNGs in data/processed
* computes blur PSNR (blurred vs sharp) per pair = blur severity proxy
* groups consecutive pairs into scenes (thumbnail change detection) and assigns WHOLE scenes
  to train / val / test so that near-duplicate frames never cross splits
* writes data/manifest.csv, data/splits/*.txt, data/prepare_summary.json, data/qc/*.jpg
"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import argparse  # Import argparse (kept for module typing/compatibility)
import re  # Import re to extract numeric frame IDs from filenames
from concurrent.futures import ThreadPoolExecutor  # Import ThreadPoolExecutor for parallel image resizing
from pathlib import Path  # Import Path for filesystem traversal

import numpy as np  # Import NumPy for random splits, percentiles, and image arrays

from . import config  # Import config to locate data output directory

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}  # Supported raw input image file extensions


def add_args(p):  # Register dataset preparation CLI options
    p.add_argument("--raw-dir", nargs="+", default=[str(Path.home() / "Downloads")],  # Root folder(s) to scan for raw pairs
                   help="folder(s) that contain (at any depth) a 'blurred' and a 'groundtruth' sub-folder, "  # Help text part 1
                        "e.g. C:\\Users\\madhu\\Downloads\\40000_42045")  # Help text part 2
    p.add_argument("--max-side", type=int, default=1280, help="max long side after resizing")  # Max resized image dimension
    p.add_argument("--val-frac", type=float, default=0.08)  # Target fraction of pairs assigned to validation split
    p.add_argument("--test-frac", type=float, default=0.22)  # Target fraction of pairs assigned to test split
    p.add_argument("--stride", type=int, default=1, help="keep every k-th pair inside each scene")  # Temporal subsampling stride
    p.add_argument("--scene-thr", type=float, default=0.15,  # Thumbnail L1 change threshold for splitting scenes
                   help="mean-abs thumbnail change above which a new scene starts (higher = fewer, bigger scenes)")  # Scene threshold help
    p.add_argument("--max-psnr", type=float, default=45.0, help="drop near-identical pairs (blur PSNR above this)")  # Filter static pairs
    p.add_argument("--seed", type=int, default=42)  # Seed for reproducible scene shuffling and QC sampling
    p.add_argument("--workers", type=int, default=8, help="I/O threads")  # Number of parallel worker threads
    p.add_argument("--limit", type=int, default=0, help="debug: only use the first N pairs")  # Debug pair cap
    p.add_argument("--force", action="store_true", help="re-create processed images")  # Overwrite existing processed PNGs


def parse_id(p: Path):  # Extract the trailing integer ID from a filename stem
    m = re.findall(r"\d+", p.stem)  # Find all digit sequences in filename without extension
    return int(m[-1]) if m else None  # Return last integer found or None if no digits


def find_pair_dirs(root: Path, max_depth: int = 4):  # Recursively find (blurred, groundtruth/sharp) directory pairs
    found = []  # Store discovered (blurred_dir, sharp_dir) tuples

    def walk(d: Path, depth: int):  # Recursive bounded-depth directory walker
        if depth > max_depth:  # Stop descending beyond max_depth
            return  # Prune deeper directories
        try:  # Guard against unreadable/permission-denied directories
            subs = [x for x in d.iterdir() if x.is_dir()]  # List immediate subdirectories
        except OSError:  # Skip directories that raise OS access errors
            return  # Abort this branch
        names = {x.name.lower(): x for x in subs}  # Map lowercase subfolder names to Paths
        gt = names.get("groundtruth") or names.get("sharp")  # Look for groundtruth or sharp folder
        if "blurred" in names and gt is not None:  # Record match if both blurred and sharp folders exist here
            found.append((names["blurred"], gt))  # Append matched folder pair
            return  # Stop descending once a pair directory is found
        for x in subs:  # Recurse into non-hidden subdirectories
            if not x.name.startswith("."):  # Ignore dot-prefixed hidden folders
                walk(x, depth + 1)  # Descend one level deeper

    walk(Path(root), 0)  # Start search from root at depth 0
    return found  # Return all discovered directory pairs


def collect_pairs(raw_dirs):  # Match blurred and sharp image files across all raw directories by numeric ID
    pairs = {}  # Deduplicated dictionary keyed by integer pair ID
    for root in raw_dirs:  # Iterate over user-specified root directories
        dirs = find_pair_dirs(Path(root))  # Find blurred/groundtruth subdirectories
        if not dirs:  # Warn if no valid subdirectories were found under this root
            print(f"[warn] no blurred/groundtruth folders under {root}")  # Print warning
        for bdir, gdir in dirs:  # Index files inside each matched (blurred, groundtruth) pair
            b = {parse_id(f): f for f in bdir.iterdir() if f.suffix.lower() in IMG_EXT and parse_id(f) is not None}  # Map blurred IDs to paths
            g = {parse_id(f): f for f in gdir.iterdir() if f.suffix.lower() in IMG_EXT and parse_id(f) is not None}  # Map sharp IDs to paths
            common = sorted(set(b) & set(g))  # Keep sorted IDs present in both folders
            print(f"[found] {bdir.parent}: {len(b)} blurred, {len(g)} groundtruth, {len(common)} matched pairs")  # Report match counts
            for i in common:  # Store each matched pair if ID not already seen
                pairs.setdefault(i, dict(id=i, blur=b[i], sharp=g[i]))  # Insert first occurrence for ID i
    return [pairs[k] for k in sorted(pairs)]  # Return pairs sorted by ascending integer ID


def process_pair(rec, out_dir: Path, max_side: int, force: bool):  # Resize, save PNGs, compute blur PSNR and thumbnail
    import cv2  # Import OpenCV lazily for resizing
    from .utils import psnr_u8, read_rgb, write_rgb  # Import image I/O and PSNR helpers
    try:  # Catch corrupt or unreadable image files without crashing the whole run
        bo = out_dir / "blurred" / f"{rec['id']:06d}.png"  # Destination path for processed blurred PNG
        so = out_dir / "sharp" / f"{rec['id']:06d}.png"  # Destination path for processed sharp PNG
        if bo.exists() and so.exists() and not force:  # Reuse existing processed images unless --force is set
            b, s = read_rgb(bo), read_rgb(so)  # Load cached processed images
        else:  # Read raw images, align/resize, and write processed PNGs
            b, s = read_rgb(rec["blur"]), read_rgb(rec["sharp"])  # Load raw blurred and sharp RGB images
            if b.shape != s.shape:  # Resize sharp image if raw dimensions differ from blurred
                s = cv2.resize(s, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)  # Match blurred resolution
            h, w = b.shape[:2]  # Read current image height and width
            if max(h, w) > max_side:  # Downscale both images identically if long side exceeds max_side
                sc = max_side / max(h, w)  # Compute uniform downscaling factor
                size = (max(int(round(w * sc)), 1), max(int(round(h * sc)), 1))  # Compute target (width, height)
                b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)  # Resize blurred image with area interpolation
                s = cv2.resize(s, size, interpolation=cv2.INTER_AREA)  # Resize sharp image with area interpolation
            write_rgb(bo, b)  # Save processed blurred PNG
            write_rgb(so, s)  # Save processed sharp PNG
        thumb = cv2.resize(s, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0  # Compute 32x32 normalized sharp thumbnail
        return dict(id=rec["id"], h=int(b.shape[0]), w=int(b.shape[1]), blur_psnr=psnr_u8(b, s),  # Return pair metadata and blur PSNR
                    thumb=thumb, blur=f"processed/blurred/{rec['id']:06d}.png",  # Store thumbnail and relative blurred path
                    sharp=f"processed/sharp/{rec['id']:06d}.png")  # Store relative sharp path
    except Exception as e:  # corrupt file
        print(f"[skip] id {rec['id']}: {e}")  # Log skipped corrupt pair
        return None  # Signal caller to filter out failed pair


def group_scenes(rows, thr):  # Partition sorted frame rows into contiguous scene clusters
    """rows sorted by id. New scene when ids are not consecutive or the thumbnail changes a lot."""
    scenes, cur, diffs = [], [0], [0.0]  # Start first scene at index 0 with zero initial diff
    for i in range(1, len(rows)):  # Compare each consecutive pair against the previous one
        d = float(np.abs(rows[i]["thumb"] - rows[i - 1]["thumb"]).mean())  # Mean absolute 32x32 thumbnail difference
        diffs.append(d)  # Record thumbnail transition score
        if rows[i]["id"] - rows[i - 1]["id"] != 1 or d > thr:  # Start new scene on ID gap or large visual change
            scenes.append(cur)  # Finalize current scene list
            cur = []  # Open a new empty scene list
        cur.append(i)  # Append row index to active scene
    scenes.append(cur)  # Append final scene
    return scenes, np.array(diffs)  # Return scene index lists and transition diff array


def assign_splits(scenes, n_total, val_frac, test_frac, seed):  # Randomly assign whole scenes to test, val, or train
    rng = np.random.default_rng(seed)  # Seed NumPy generator for reproducible split assignment
    target = {"test": int(round(n_total * test_frac)), "val": int(round(n_total * val_frac))}  # Target frame counts
    count = {"test": 0, "val": 0, "train": 0}  # Track running frame count per split
    out = {}  # Map scene index -> split name
    for si in rng.permutation(len(scenes)):  # Iterate over scenes in random order
        size = len(scenes[si])  # Number of frames in scene si
        for sp in ("test", "val"):  # Try assigning scene to test first, then val
            if count[sp] < target[sp] and count[sp] + size <= target[sp] * 1.25 + 5:  # Avoid huge split overshoot
                out[si] = sp  # Assign scene si to split sp
                break  # Stop checking splits for this scene
        else:  # Assign remaining scenes to train
            out[si] = "train"  # Fallback split is train
        count[out[si]] += size  # Update assigned frame count
    return out  # Return scene-to-split mapping


def run(args):  # Execute full dataset preparation, splitting, and QC generation
    import cv2  # Import OpenCV lazily for QC blending/resizing
    import pandas as pd  # Import pandas for writing manifest.csv
    from tqdm import tqdm  # Import tqdm for progress bar
    from .utils import save_json, write_rgb, read_rgb  # Import JSON and image I/O helpers

    pairs = collect_pairs(args.raw_dir)  # Scan raw directories for matched blurred/sharp pairs
    if not pairs:  # Abort if no pairs were discovered
        raise SystemExit("No blurred/groundtruth pairs found. Check --raw-dir.")  # Exit with helpful error
    if args.limit:  # Truncate pair list when debugging with --limit
        pairs = pairs[: args.limit]  # Keep first N pairs
    print(f"{len(pairs)} pairs found -> processing (max side {args.max_side}px)")  # Print discovered pair count

    out_dir = config.data_dir() / "processed"  # Destination folder for resized PNGs
    with ThreadPoolExecutor(args.workers) as ex:  # Process image pairs concurrently across threads
        res = list(tqdm(ex.map(lambda r: process_pair(r, out_dir, args.max_side, args.force), pairs),  # Map process_pair over pairs
                        total=len(pairs), desc="resize+psnr"))  # Show progress bar
    rows = [r for r in res if r is not None]  # Keep successfully processed pairs
    n_bad = len(pairs) - len(rows)  # Count unreadable or corrupt pairs

    scenes, diffs = group_scenes(rows, args.scene_thr)  # Group frames into scenes by ID continuity and visual similarity
    sizes = np.array([len(s) for s in scenes])  # Compute frame count per scene
    print(f"scenes: {len(scenes)} (size min/median/max = {sizes.min()}/{int(np.median(sizes))}/{sizes.max()}); "  # Print scene size stats
          f"thumbnail-change percentiles 50/90/99 = {np.percentile(diffs, [50, 90, 99]).round(3).tolist()}")  # Print thumbnail diff percentiles
    if sizes.max() > 0.3 * len(rows):  # Warn if a single scene dominates the dataset
        print("[warn] one scene holds >30% of the data -> consider lowering --scene-thr")  # Suggest lowering threshold

    assign = assign_splits(scenes, len(rows), args.val_frac, args.test_frac, args.seed)  # Assign whole scenes to splits
    out_rows, dropped_psnr = [], 0  # Collect manifest rows and count near-identical dropped pairs
    for si, idxs in enumerate(scenes):  # Iterate over each scene and its frame indices
        for k, i in enumerate(idxs[:: max(args.stride, 1)]):  # Subsample frames within scene by stride
            r = rows[i]  # Fetch frame metadata
            if r["blur_psnr"] > args.max_psnr:  # Drop pairs where blurred is nearly identical to sharp
                dropped_psnr += 1  # Increment dropped counter
                continue  # Skip adding to manifest
            out_rows.append(dict(id=r["id"], split=assign[si], scene=si, blur=r["blur"], sharp=r["sharp"],  # Append manifest record
                                 width=r["w"], height=r["h"], blur_psnr=round(r["blur_psnr"], 3)))  # Round blur_psnr to 3 decimals
    df = pd.DataFrame(out_rows).sort_values("id")  # Build sorted manifest DataFrame
    data = config.data_dir()  # Resolve data root directory
    data.mkdir(parents=True, exist_ok=True)  # Ensure data directory exists
    df.to_csv(data / "manifest.csv", index=False)  # Write manifest.csv
    (data / "splits").mkdir(exist_ok=True)  # Create splits text folder
    for sp in ("train", "val", "test"):  # Write per-split filename lists
        (data / "splits" / f"{sp}.txt").write_text("\n".join(f"{i:06d}.png" for i in df[df.split == sp]["id"]))  # Save frame filenames

    # leakage check
    sc = {sp: set(df[df.split == sp]["scene"]) for sp in ("train", "val", "test")}  # Collect scene IDs per split
    assert not (sc["train"] & sc["val"] or sc["train"] & sc["test"] or sc["val"] & sc["test"]), "scene overlap!"  # Assert zero scene leakage

    summary = {  # Assemble dataset summary dictionary
        "pairs_found": len(pairs), "unreadable": n_bad, "dropped_near_identical": dropped_psnr,  # Counts of found and filtered pairs
        "scenes": len(scenes), "scene_thr": args.scene_thr, "max_side": args.max_side,  # Scene grouping parameters
        "splits": {sp: dict(pairs=int((df.split == sp).sum()), scenes=len(sc[sp]),  # Per-split pair and scene counts
                            blur_psnr_mean=float(df[df.split == sp]["blur_psnr"].mean()))  # Per-split mean blur PSNR
                   for sp in ("train", "val", "test")},  # Build stats for all 3 splits
    }  # End summary dictionary
    save_json(summary, data / "prepare_summary.json")  # Save preparation summary JSON

    # QC overlays: blurred | sharp | 50/50 blend
    qc = data / "qc"  # Output folder for alignment quality-control strips
    rng = np.random.default_rng(args.seed)  # Seed sampler for QC image selection
    for i in rng.choice(df["id"].values, size=min(8, len(df)), replace=False):  # Pick up to 8 random pairs
        r = df[df.id == i].iloc[0]  # Look up manifest row for ID i
        b, s = read_rgb(data / r["blur"]), read_rgb(data / r["sharp"])  # Load processed blurred and sharp images
        strip = np.hstack([b, s, cv2.addWeighted(b, 0.5, s, 0.5, 0)])  # Stack blurred, sharp, and 50/50 overlay horizontally
        sc_ = 1800 / strip.shape[1]  # Compute scale factor to fit strip width to 1800px
        strip = cv2.resize(strip, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA)  # Resize QC strip
        write_rgb(qc / f"pair_{int(i):06d}.jpg", strip)  # Save QC JPEG

    print("\n=== split summary ===")  # Print summary header
    for sp, v in summary["splits"].items():  # Print per-split counts and mean blur PSNR
        print(f"{sp:>5}: {v['pairs']:5d} pairs, {v['scenes']:4d} scenes, mean blur PSNR {v['blur_psnr_mean']:.2f} dB")  # Format split line
    print(f"dropped: {n_bad} unreadable, {dropped_psnr} near-identical (PSNR>{args.max_psnr})")  # Print filtered counts
    print(f"manifest: {data / 'manifest.csv'}\nQC overlays (check alignment!): {qc}")  # Print output paths
