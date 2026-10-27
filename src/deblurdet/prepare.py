"""Phase 2: dataset preparation.

* finds <raw>/blurred and <raw>/groundtruth folders (any depth), pairs files by numeric id
* resizes each pair identically (long side <= --max-side) and stores PNGs in data/processed
* computes blur PSNR (blurred vs sharp) per pair = blur severity proxy
* groups consecutive pairs into scenes (thumbnail change detection) and assigns WHOLE scenes
  to train / val / test so that near-duplicate frames never cross splits
* writes data/manifest.csv, data/splits/*.txt, data/prepare_summary.json, data/qc/*.jpg
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import config

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def add_args(p):
    p.add_argument("--raw-dir", nargs="+", default=[str(Path.home() / "Downloads")],
                   help="folder(s) that contain (at any depth) a 'blurred' and a 'groundtruth' sub-folder, "
                        "e.g. C:\\Users\\madhu\\Downloads\\40000_42045")
    p.add_argument("--max-side", type=int, default=1280, help="max long side after resizing")
    p.add_argument("--val-frac", type=float, default=0.08)
    p.add_argument("--test-frac", type=float, default=0.22)
    p.add_argument("--stride", type=int, default=1, help="keep every k-th pair inside each scene")
    p.add_argument("--scene-thr", type=float, default=0.15,
                   help="mean-abs thumbnail change above which a new scene starts (higher = fewer, bigger scenes)")
    p.add_argument("--max-psnr", type=float, default=45.0, help="drop near-identical pairs (blur PSNR above this)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8, help="I/O threads")
    p.add_argument("--limit", type=int, default=0, help="debug: only use the first N pairs")
    p.add_argument("--force", action="store_true", help="re-create processed images")


def parse_id(p: Path):
    m = re.findall(r"\d+", p.stem)
    return int(m[-1]) if m else None


def find_pair_dirs(root: Path, max_depth: int = 4):
    found = []

    def walk(d: Path, depth: int):
        if depth > max_depth:
            return
        try:
            subs = [x for x in d.iterdir() if x.is_dir()]
        except OSError:
            return
        names = {x.name.lower(): x for x in subs}
        gt = names.get("groundtruth") or names.get("sharp")
        if "blurred" in names and gt is not None:
            found.append((names["blurred"], gt))
            return
        for x in subs:
            if not x.name.startswith("."):
                walk(x, depth + 1)

    walk(Path(root), 0)
    return found


def collect_pairs(raw_dirs):
    pairs = {}
    for root in raw_dirs:
        dirs = find_pair_dirs(Path(root))
        if not dirs:
            print(f"[warn] no blurred/groundtruth folders under {root}")
        for bdir, gdir in dirs:
            b = {parse_id(f): f for f in bdir.iterdir() if f.suffix.lower() in IMG_EXT and parse_id(f) is not None}
            g = {parse_id(f): f for f in gdir.iterdir() if f.suffix.lower() in IMG_EXT and parse_id(f) is not None}
            common = sorted(set(b) & set(g))
            print(f"[found] {bdir.parent}: {len(b)} blurred, {len(g)} groundtruth, {len(common)} matched pairs")
            for i in common:
                pairs.setdefault(i, dict(id=i, blur=b[i], sharp=g[i]))
    return [pairs[k] for k in sorted(pairs)]


def process_pair(rec, out_dir: Path, max_side: int, force: bool):
    import cv2
    from .utils import psnr_u8, read_rgb, write_rgb
    try:
        bo = out_dir / "blurred" / f"{rec['id']:06d}.png"
        so = out_dir / "sharp" / f"{rec['id']:06d}.png"
        if bo.exists() and so.exists() and not force:
            b, s = read_rgb(bo), read_rgb(so)
        else:
            b, s = read_rgb(rec["blur"]), read_rgb(rec["sharp"])
            if b.shape != s.shape:
                s = cv2.resize(s, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
            h, w = b.shape[:2]
            if max(h, w) > max_side:
                sc = max_side / max(h, w)
                size = (max(int(round(w * sc)), 1), max(int(round(h * sc)), 1))
                b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
                s = cv2.resize(s, size, interpolation=cv2.INTER_AREA)
            write_rgb(bo, b)
            write_rgb(so, s)
        thumb = cv2.resize(s, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return dict(id=rec["id"], h=int(b.shape[0]), w=int(b.shape[1]), blur_psnr=psnr_u8(b, s),
                    thumb=thumb, blur=f"processed/blurred/{rec['id']:06d}.png",
                    sharp=f"processed/sharp/{rec['id']:06d}.png")
    except Exception as e:  # corrupt file
        print(f"[skip] id {rec['id']}: {e}")
        return None


def group_scenes(rows, thr):
    """rows sorted by id. New scene when ids are not consecutive or the thumbnail changes a lot."""
    scenes, cur, diffs = [], [0], [0.0]
    for i in range(1, len(rows)):
        d = float(np.abs(rows[i]["thumb"] - rows[i - 1]["thumb"]).mean())
        diffs.append(d)
        if rows[i]["id"] - rows[i - 1]["id"] != 1 or d > thr:
            scenes.append(cur)
            cur = []
        cur.append(i)
    scenes.append(cur)
    return scenes, np.array(diffs)


def assign_splits(scenes, n_total, val_frac, test_frac, seed):
    rng = np.random.default_rng(seed)
    target = {"test": int(round(n_total * test_frac)), "val": int(round(n_total * val_frac))}
    count = {"test": 0, "val": 0, "train": 0}
    out = {}
    for si in rng.permutation(len(scenes)):
        size = len(scenes[si])
        for sp in ("test", "val"):
            if count[sp] < target[sp] and count[sp] + size <= target[sp] * 1.25 + 5:
                out[si] = sp
                break
        else:
            out[si] = "train"
        count[out[si]] += size
    return out


def run(args):
    import cv2
    import pandas as pd
    from tqdm import tqdm
    from .utils import save_json, write_rgb, read_rgb

    pairs = collect_pairs(args.raw_dir)
    if not pairs:
        raise SystemExit("No blurred/groundtruth pairs found. Check --raw-dir.")
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"{len(pairs)} pairs found -> processing (max side {args.max_side}px)")

    out_dir = config.data_dir() / "processed"
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(tqdm(ex.map(lambda r: process_pair(r, out_dir, args.max_side, args.force), pairs),
                        total=len(pairs), desc="resize+psnr"))
    rows = [r for r in res if r is not None]
    n_bad = len(pairs) - len(rows)

    scenes, diffs = group_scenes(rows, args.scene_thr)
    sizes = np.array([len(s) for s in scenes])
    print(f"scenes: {len(scenes)} (size min/median/max = {sizes.min()}/{int(np.median(sizes))}/{sizes.max()}); "
          f"thumbnail-change percentiles 50/90/99 = {np.percentile(diffs, [50, 90, 99]).round(3).tolist()}")
    if sizes.max() > 0.3 * len(rows):
        print("[warn] one scene holds >30% of the data -> consider lowering --scene-thr")

    assign = assign_splits(scenes, len(rows), args.val_frac, args.test_frac, args.seed)
    out_rows, dropped_psnr = [], 0
    for si, idxs in enumerate(scenes):
        for k, i in enumerate(idxs[:: max(args.stride, 1)]):
            r = rows[i]
            if r["blur_psnr"] > args.max_psnr:
                dropped_psnr += 1
                continue
            out_rows.append(dict(id=r["id"], split=assign[si], scene=si, blur=r["blur"], sharp=r["sharp"],
                                 width=r["w"], height=r["h"], blur_psnr=round(r["blur_psnr"], 3)))
    df = pd.DataFrame(out_rows).sort_values("id")
    data = config.data_dir()
    data.mkdir(parents=True, exist_ok=True)
    df.to_csv(data / "manifest.csv", index=False)
    (data / "splits").mkdir(exist_ok=True)
    for sp in ("train", "val", "test"):
        (data / "splits" / f"{sp}.txt").write_text("\n".join(f"{i:06d}.png" for i in df[df.split == sp]["id"]))

    # leakage check
    sc = {sp: set(df[df.split == sp]["scene"]) for sp in ("train", "val", "test")}
    assert not (sc["train"] & sc["val"] or sc["train"] & sc["test"] or sc["val"] & sc["test"]), "scene overlap!"

    summary = {
        "pairs_found": len(pairs), "unreadable": n_bad, "dropped_near_identical": dropped_psnr,
        "scenes": len(scenes), "scene_thr": args.scene_thr, "max_side": args.max_side,
        "splits": {sp: dict(pairs=int((df.split == sp).sum()), scenes=len(sc[sp]),
                            blur_psnr_mean=float(df[df.split == sp]["blur_psnr"].mean()))
                   for sp in ("train", "val", "test")},
    }
    save_json(summary, data / "prepare_summary.json")

    # QC overlays: blurred | sharp | 50/50 blend
    qc = data / "qc"
    rng = np.random.default_rng(args.seed)
    for i in rng.choice(df["id"].values, size=min(8, len(df)), replace=False):
        r = df[df.id == i].iloc[0]
        b, s = read_rgb(data / r["blur"]), read_rgb(data / r["sharp"])
        strip = np.hstack([b, s, cv2.addWeighted(b, 0.5, s, 0.5, 0)])
        sc_ = 1800 / strip.shape[1]
        strip = cv2.resize(strip, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA)
        write_rgb(qc / f"pair_{int(i):06d}.jpg", strip)

    print("\n=== split summary ===")
    for sp, v in summary["splits"].items():
        print(f"{sp:>5}: {v['pairs']:5d} pairs, {v['scenes']:4d} scenes, mean blur PSNR {v['blur_psnr_mean']:.2f} dB")
    print(f"dropped: {n_bad} unreadable, {dropped_psnr} near-identical (PSNR>{args.max_psnr})")
    print(f"manifest: {data / 'manifest.csv'}\nQC overlays (check alignment!): {qc}")
