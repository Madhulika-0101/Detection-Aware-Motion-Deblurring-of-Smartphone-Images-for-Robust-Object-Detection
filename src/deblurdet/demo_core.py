"""Logic behind the Streamlit demo (no Streamlit imports, so it can be tested on its own)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import hashlib  # Import hashlib for fast content hashing of images as cache keys
import io  # Import io for in-memory ZIP creation
import time  # Import time to measure per-variant restoration latency
import zipfile  # Import zipfile to bundle downloadable results
from collections import OrderedDict  # Import OrderedDict for bounded LRU caches
from dataclasses import dataclass  # Import dataclass for Variant and DetectorSpec records
from pathlib import Path  # Import Path (kept for path typing)

import cv2  # Import OpenCV for image decoding, resizing, drawing, and colormaps
import numpy as np  # Import NumPy for array metrics and detection filtering

from . import config  # Import config to locate runs_dir

RUN_LABELS = {  # Friendly UI labels for trained restoration runs
    "deblurdet": "DeblurDet (ours: NAFNet-16, L1+FFT+det.)",  # Full DeblurDet model
    "nafnet16_l1": "NAFNet-16 (ours, L1 only)",  # NAFNet L1 baseline
    "unet_l1": "Small U-Net (ours, L1)",  # Small U-Net L1 baseline
    "abl_ld010": "DeblurDet, lambda_d = 0.1 (ours)",  # Lambda_d=0.1 ablation
    "abl_w24": "DeblurDet, width 24 (ours)",  # Width-24 ablation
    "ld050": "DeblurDet, lambda_d = 0.5 (ours)",  # Lambda_d=0.5 variant
    "ld100": "DeblurDet, lambda_d = 1.0 (ours)",  # Lambda_d=1.0 variant
    "abl_no_det": "NAFNet-16, L1+FFT (ours)",  # No-detection-loss ablation
    "abl_no_freq": "NAFNet-16, L1+det. (ours)",  # No-FFT-loss ablation
    "abl_ld001": "DeblurDet, lambda_d = 0.01 (ours)",  # Lambda_d=0.01 ablation
}  # End RUN_LABELS
RUN_ORDER = ["deblurdet", "nafnet16_l1", "unet_l1", "abl_ld010", "abl_w24", "ld050", "ld100", "abl_no_det", "abl_no_freq", "abl_ld001"]  # UI display order
HIDE_RUNS = {"probe"}  # Run names hidden from the UI selector
DET_LABELS = {"ft_blurred": "YOLOv8s fine-tuned on blurred (ours, seed 0)", "ft_blurred_s1": "YOLOv8s fine-tuned on blurred (ours, seed 1)",  # Detector labels
              "ft_sharp": "YOLOv8s fine-tuned on sharp (control)"}  # Sharp control detector label
CONF_FLOOR = 0.05  # detections are computed once at this confidence; the slider only filters


@dataclass(frozen=True)  # Immutable descriptor for a restoration variant
class Variant:  # Represents one selectable restoration column in the UI
    key: str  # Unique identifier (e.g. 'original', 'deblurdet', 'unsharp')
    label: str  # Human-readable label shown in UI
    kind: str  # original | run | pretrained | classical


@dataclass(frozen=True)  # Immutable descriptor for a selectable object detector
class DetectorSpec:  # Represents one selectable detector row in the UI
    key: str  # Unique identifier ('base' or fine-tuned run folder name)
    label: str  # Human-readable label shown in UI
    weights: str  # Path or filename of YOLO .pt weights


def list_variants() -> list[Variant]:  # Discover all available restoration variants (original, runs, pretrained, classical)
    from . import pretrained  # Import pretrained registry lazily
    from .methods import available_runs  # Import trained run scanner
    out = [Variant("original", "Original (blurred input)", "original")]  # Always include raw blurred input first
    runs = [r for r in available_runs() if r not in HIDE_RUNS]  # Collect trained runs excluding hidden ones
    runs.sort(key=lambda r: (RUN_ORDER.index(r) if r in RUN_ORDER else len(RUN_ORDER), r))  # Sort by RUN_ORDER then alpha
    out += [Variant(r, RUN_LABELS.get(r, r), "run") for r in runs]  # Add trained run variants
    out += [Variant(k, pretrained.SPECS[k]["label"], "pretrained") for k in pretrained.available()]  # Add available pretrained NAFNets
    out += [Variant("unsharp", "Unsharp mask (classical)", "classical"), Variant("wiener", "Wiener deconvolution (classical)", "classical")]  # Add classical baselines
    return out  # Return ordered variant list


def list_detectors() -> list[DetectorSpec]:  # Discover off-the-shelf YOLOv8s plus fine-tuned detectors in runs/yolo_ft
    out = [DetectorSpec("base", "Off-the-shelf YOLOv8s", "yolov8s.pt")]  # Always include off-the-shelf YOLOv8s
    d = config.runs_dir() / "yolo_ft"  # Locate fine-tuned YOLO runs directory
    if d.exists():  # Scan subfolders if yolo_ft exists
        for p in sorted(d.iterdir()):  # Iterate sorted run folders
            w = p / "weights" / "best.pt"  # Expected path to best fine-tuned weights
            if w.exists():  # Register detector if weights file exists
                out.append(DetectorSpec(p.name, DET_LABELS.get(p.name, p.name), str(w)))  # Append DetectorSpec
    return out  # Return list of available detectors


# ------------------------------------------------------------------ engine
class Engine:  # Stateful backend managing loaded models and LRU caches for instant UI updates
    """Holds loaded models and small caches, so that sliders and re-runs are instant."""

    def __init__(self, tile: int = 512, overlap: int = 32, max_cache: int = 96):  # Initialize caches and tiling config
        from .utils import get_device  # Import device selector lazily
        self.device = get_device()  # Select CUDA GPU if available else CPU
        self.tile, self.overlap, self.max_cache = tile, overlap, max_cache  # Store inference tiling and cache cap
        self._models, self._dets = {}, {}  # Lazy-loaded restoration and detector model dictionaries
        self._rc, self._dc = OrderedDict(), OrderedDict()  # LRU caches for restorations and detections
        self._blur_ref = None  # Cached sharpness distributions from test split

    # -- helpers
    @staticmethod  # Static method since digest does not depend on Engine state
    def digest(img: np.ndarray) -> str:  # Compute short deterministic hash of an image array
        return hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=12).hexdigest()  # 12-byte BLAKE2b hex digest

    def _put(self, cache, key, val):  # Insert value into bounded LRU OrderedDict and return it
        cache[key] = val  # Store entry
        cache.move_to_end(key)  # Mark key as most recently used
        while len(cache) > self.max_cache:  # Evict oldest entries if cache exceeds capacity
            cache.popitem(last=False)  # Drop least recently used item
        return val  # Return stored value

    def gpu_info(self) -> str:  # Format human-readable GPU name, total VRAM, and allocated VRAM string
        import torch  # Import PyTorch lazily
        if self.device.type != "cuda":  # Handle CPU-only environments
            return "CPU (no CUDA GPU found)"  # Return CPU notice
        p = torch.cuda.get_device_properties(0)  # Query primary GPU properties
        used = torch.cuda.memory_allocated() / 2 ** 30  # Read allocated VRAM in GiB
        return f"{p.name} · {p.total_memory / 2 ** 30:.1f} GiB · in use by models {used:.2f} GiB"  # Format caption

    # -- restoration
    def _model(self, v: Variant):  # Lazy-load and cache a learned restoration model for variant v
        if v.key not in self._models:  # Load model only on first use
            from .methods import load_model_any  # Import unified model loader
            self._models[v.key] = load_model_any(v.key, self.device)[0]  # Cache loaded model instance
        return self._models[v.key]  # Return cached model

    def restore(self, img: np.ndarray, v: Variant):  # Restore image with variant v using LRU cache
        """-> (restored uint8 RGB image, milliseconds). Results are cached per image / variant / tile size."""
        if v.kind == "original":  # Pass through original blurred image with zero latency
            return img, 0.0  # Unchanged image and 0 ms
        key = (self.digest(img), v.key, self.tile)  # Build cache key from image hash, variant, and tile size
        if key in self._rc:  # Return cached restoration result if already computed
            return self._rc[key]  # Cache hit
        t0 = time.perf_counter()  # Start restoration timer
        if v.kind == "classical":  # Run classical CPU restoration baseline
            from .classical import unsharp_mask, wiener_deblur  # Import classical filters
            out = unsharp_mask(img) if v.key == "unsharp" else wiener_deblur(img)  # Apply unsharp or Wiener
        else:  # Run learned neural restoration model
            from .restore import restore_image  # Import tiled neural restoration helper
            out = restore_image(self._model(v), img, self.device, self.tile, self.overlap)  # Infer restored RGB image
            if self.device.type == "cuda":  # Synchronize CUDA before stopping timer
                import torch  # Import PyTorch lazily
                torch.cuda.synchronize()  # Wait for GPU kernels to finish
        return self._put(self._rc, key, (out, (time.perf_counter() - t0) * 1000))  # Cache and return (image, ms)

    # -- detection
    def _detector(self, spec: DetectorSpec):  # Lazy-load and cache YOLO detector weights
        if spec.key not in self._dets:  # Load detector only on first use
            from .detect import load_yolo  # Import YOLO loader
            self._dets[spec.key] = load_yolo(spec.weights)  # Cache loaded YOLO instance
        return self._dets[spec.key]  # Return cached detector

    def names(self, spec: DetectorSpec) -> dict:  # Return integer-keyed class name map for a detector
        return {int(k): v for k, v in self._detector(spec).names.items()}  # Normalize keys to int

    def detect(self, img: np.ndarray, spec: DetectorSpec) -> np.ndarray:  # Detect objects at CONF_FLOOR with LRU cache
        """-> [N,6] (x1,y1,x2,y2 normalised, conf, cls) with conf >= CONF_FLOOR, cached."""
        key = (self.digest(img), spec.key)  # Cache key from image hash and detector key
        if key in self._dc:  # Return cached detections if available
            return self._dc[key]  # Cache hit
        from .detect import predict_boxes  # Import YOLO prediction helper
        d = predict_boxes(self._detector(spec), [img], imgsz=640, conf=CONF_FLOOR, iou=0.7, max_det=100)[0]  # Run YOLO
        return self._put(self._dc, key, d)  # Cache and return [N, 6] detections

    # -- blur meter
    def blur_reference(self):  # Compute or return cached test-set sharpness distributions for blur meter
        """Laplacian-sharpness scores of up to 60 blurred and 60 sharp test frames (None if the data is not available)."""
        if self._blur_ref is None:  # Compute reference distributions once on first call
            try:  # Guard against missing test data in standalone demo mode
                from .utils import load_items, read_rgb  # Import test manifest and image reader
                items = load_items("test")  # Load test split items
                idx = np.linspace(0, len(items) - 1, min(60, len(items))).astype(int)  # Sample up to 60 evenly spaced items
                b = [sharpness_score(read_rgb(items[i]["blur"])) for i in idx]  # Compute sharpness of blurred samples
                s = [sharpness_score(read_rgb(items[i]["sharp"])) for i in idx]  # Compute sharpness of sharp samples
                self._blur_ref = (np.array(b), np.array(s))  # Cache reference arrays
            except (Exception, SystemExit):  # Mark unavailable if test dataset is missing
                self._blur_ref = False  # Sentinel indicating missing reference data
        return self._blur_ref or None  # Return (b, s) tuple or None


# ------------------------------------------------------------------ images
def sharpness_score(img: np.ndarray) -> float:  # Compute log10 Laplacian variance sharpness score at 640px
    """log10 of the variance of the Laplacian at 640 px long side (lower = blurrier)."""
    h, w = img.shape[:2]  # Read image height and width
    s = 640 / max(h, w)  # Scale factor to normalize long side to 640px
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)  # Resize & convert to gray
    return float(np.log10(cv2.Laplacian(g, cv2.CV_64F).var() + 1e-9))  # Return log10(Laplacian variance)


def blur_verdict(score: float, ref):  # Compare sharpness score against reference blurred/sharp test distributions
    """Compare with the reference distributions -> (text, is_blurry)."""
    if ref is None:  # Return neutral status when reference data is unavailable
        return "no reference data available", None  # Unknown blur verdict
    b, s = ref  # Unpack blurred and sharp reference score arrays
    thr = (np.median(b) + np.median(s)) / 2  # Midpoint threshold between blurred and sharp medians
    pb = float((b < score).mean() * 100)  # Percentile rank among blurred test frames
    ps = float((s < score).mean() * 100)  # Percentile rank among sharp test frames
    blurry = bool(score < thr)  # Classify image as blurry if below midpoint threshold
    return (f"sharper than {pb:.0f}% of the blurred and {ps:.0f}% of the sharp test frames", blurry)  # Return summary & flag


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:  # Downscale image so longest edge <= max_side
    h, w = img.shape[:2]  # Read current dimensions
    if max_side and max(h, w) > max_side:  # Resize only when max_side > 0 and image exceeds it
        s = max_side / max(h, w)  # Compute uniform downscale ratio
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)  # Resize with area filter
    return img  # Return original image unchanged


def decode_image(data: bytes) -> np.ndarray:  # Decode raw uploaded image bytes into uint8 RGB array
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # Decode bytes as BGR image
    if arr is None:  # Raise error if bytes do not form a valid image
        raise ValueError("cannot decode this image")  # Report invalid image data
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB


def motion_blur(img: np.ndarray, length: int, angle: float) -> np.ndarray:  # Apply synthetic linear motion blur
    from .classical import motion_psf  # Import PSF generator
    length = max(3, int(length) | 1)  # Enforce odd kernel length >= 3
    k = motion_psf(length, float(angle))  # Build normalized linear motion kernel
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)  # Convolve image with reflect borders


def change_stats(orig: np.ndarray, restored: np.ndarray):  # Compute mean absolute pixel change and PSNR vs original
    from .utils import psnr_u8  # Import PSNR helper
    diff = np.abs(orig.astype(np.float32) - restored.astype(np.float32))  # Compute per-pixel absolute difference
    return float(diff.mean()), psnr_u8(restored, orig)  # Return mean |delta| in [0,255] and PSNR in dB


def heatmap(orig: np.ndarray, restored: np.ndarray, gain: float = 10.0) -> np.ndarray:  # Render amplified diff heatmap
    d = np.abs(orig.astype(np.float32) - restored.astype(np.float32)).mean(2) * gain  # Mean RGB diff scaled by gain
    c = cv2.applyColorMap(np.clip(d, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)  # Apply Inferno colormap (BGR)
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)  # Convert BGR heatmap to RGB


def quality_vs(sharp: np.ndarray, img: np.ndarray):  # Compute PSNR and SSIM of img relative to sharp reference
    from skimage.metrics import structural_similarity  # Import SSIM metric lazily
    from .utils import psnr_u8  # Import PSNR helper
    if sharp.shape != img.shape:  # Return NaNs if spatial dimensions do not match
        return float("nan"), float("nan")  # Shape mismatch fallback
    return psnr_u8(img, sharp), float(structural_similarity(img, sharp, channel_axis=2, data_range=255))  # Return (PSNR, SSIM)


# ------------------------------------------------------------------ detections
def filter_dets(d: np.ndarray, conf: float) -> np.ndarray:  # Filter [N,6] detections by confidence threshold
    return d[d[:, 4] >= conf] if len(d) else d  # Return matching rows or empty array


def only_in(a: np.ndarray, b: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:  # Find boxes in `a` not matched in `b`
    """Boolean mask over rows of `a`: True if no box of `b` with the same class overlaps it by IoU >= iou_thr."""
    from .detect import box_iou  # Import vectorized IoU helper
    if len(a) == 0:  # Return empty boolean mask if `a` has no boxes
        return np.zeros(0, bool)  # Empty mask
    if len(b) == 0:  # All boxes in `a` are novel if `b` has no boxes
        return np.ones(len(a), bool)  # All True mask
    iou = box_iou(a[:, :4], b[:, :4]) * (a[:, 5:6] == b[None, :, 5])  # Same-class pairwise IoU matrix
    return iou.max(1) < iou_thr  # True where max overlap with any same-class box in `b` is below threshold


def score_reference(dets: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> dict:  # Count matched reference boxes
    """Greedy matching of detections (descending confidence) to reference boxes gt=[G,5] (cls,x1,y1,x2,y2)."""
    from .detect import box_iou  # Import vectorized IoU helper
    total = len(gt)  # Total number of reference ground-truth boxes
    if total == 0 or len(dets) == 0:  # Return zero matches if either predictions or GT are empty
        return dict(found=0, total=total, extra=len(dets), recall=0.0)  # Empty match summary
    iou = box_iou(dets[:, :4], gt[:, 1:5]) * (dets[:, 5:6] == gt[None, :, 0])  # Same-class IoU matrix [N, G]
    used, matched = np.zeros(total, bool), 0  # Track claimed GT boxes and total matched predictions
    for i in np.argsort(-dets[:, 4]):  # Process detections from highest to lowest confidence
        c = np.where(used, -1.0, iou[i])  # Mask already-matched GT boxes
        j = int(c.argmax())  # Best remaining GT index
        if c[j] >= iou_thr:  # Claim match if IoU >= threshold
            used[j] = True  # Mark GT box j as found
            matched += 1  # Increment matched prediction count
    return dict(found=int(used.sum()), total=total, extra=len(dets) - matched, recall=float(used.sum()) / total)  # Return counts


def _color(k: int):  # Deterministically map class index k to an RGB color tuple
    hsv = np.uint8([[[(int(k) * 37) % 180, 230, 255]]])  # Pick spread-out HSV hue
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])  # Convert HSV to RGB int tuple


def draw(img: np.ndarray, dets: np.ndarray, names: dict, highlight=None, labels: bool = True) -> np.ndarray:  # Draw boxes
    """Draw boxes with 'class conf' labels. Rows with highlight=True are drawn thick in magenta and tagged NEW."""
    out = np.ascontiguousarray(img.copy())  # Copy image into contiguous buffer
    h, w = out.shape[:2]  # Read image height and width
    th = max(2, w // 330)  # Scale box stroke thickness with image width
    fs = max(0.45, w / 1700)  # Scale font size with image width
    for i, (x1, y1, x2, y2, c, k) in enumerate(dets):  # Draw each detection box
        hl = highlight is not None and len(highlight) > i and bool(highlight[i])  # Check if box should be highlighted
        col = (255, 0, 200) if hl else _color(k)  # Magenta for highlighted NEW boxes, else class color
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))  # Convert normalized coords to pixels
        cv2.rectangle(out, p1, p2, col, th * (2 if hl else 1))  # Draw rectangle (double thickness when highlighted)
        if labels:  # Optionally draw filled label badge with class name and confidence
            txt = f"{'NEW ' if hl else ''}{names.get(int(k), int(k))} {c:.2f}"  # Build label text
            (tw, tt), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th // 2))  # Measure text bounding box
            y0 = max(p1[1], tt + 4)  # Keep label badge inside top edge of image
            cv2.rectangle(out, (p1[0], y0 - tt - 4), (p1[0] + tw + 4, y0 + 2), col, -1)  # Draw solid label background
            cv2.putText(out, txt, (p1[0] + 2, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, th // 2), cv2.LINE_AA)  # Render black text
    return out  # Return annotated image


def draw_reference(img: np.ndarray, gt: np.ndarray, names: dict) -> np.ndarray:  # Draw sharp-frame reference boxes
    d = np.concatenate([gt[:, 1:5], np.ones((len(gt), 1)), gt[:, :1]], 1) if len(gt) else np.zeros((0, 6))  # Convert [G,5] to [G,6]
    return draw(img, d, names, labels=False)  # Draw boxes without confidence labels


def det_table(dets: np.ndarray, names: dict, highlight=None):  # Build sorted pandas DataFrame of detections for UI table
    import pandas as pd  # Import pandas lazily
    rows = []  # Collect table row dictionaries
    for i, (x1, y1, x2, y2, c, k) in enumerate(dets):  # Convert each detection to a display row
        rows.append({"class": names.get(int(k), int(k)), "confidence": round(float(c), 3),  # Class name and rounded conf
                     "box size (% of image)": round(float((x2 - x1) * (y2 - y1)) * 100, 2),  # Relative area percentage
                     "new vs off-the-shelf": "yes" if (highlight is not None and len(highlight) > i and highlight[i]) else ""})  # Novelty flag
    df = pd.DataFrame(rows, columns=["class", "confidence", "box size (% of image)", "new vs off-the-shelf"])  # Construct DataFrame
    return df.sort_values("confidence", ascending=False).reset_index(drop=True) if len(df) else df  # Sort descending by confidence


def to_png(img: np.ndarray) -> bytes:  # Encode an RGB NumPy image to PNG bytes
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))  # Convert RGB to BGR and PNG-encode
    return buf.tobytes()  # Return raw PNG bytes


def make_zip(files: dict) -> bytes:  # Package images and CSV strings into an in-memory ZIP archive
    """files: name -> RGB image (png) or str/bytes."""
    bio = io.BytesIO()  # Allocate in-memory binary buffer
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:  # Open compressed ZIP archive writer
        for name, v in files.items():  # Write each entry into the archive
            z.writestr(name, to_png(v) if isinstance(v, np.ndarray) else v)  # Encode arrays as PNG or write text/bytes
    return bio.getvalue()  # Return complete ZIP bytes


# ------------------------------------------------------------------ test-set browser
def test_items():  # Load test evaluation items annotated with blur-severity terciles
    """Evaluation items of the test split with a tercile label (heavy / medium / light blur)."""
    from .utils import eval_items  # Import evaluation item loader lazily
    items = eval_items("test")  # Load test items with >=1 pseudo-label box
    bp = np.array([it["blur_psnr"] for it in items])  # Extract blur_psnr array
    q1, q2 = np.quantile(bp, [1 / 3, 2 / 3])  # Compute tercile cutoffs
    for it, v in zip(items, bp):  # Tag each item with its blur tercile label
        it["tercile"] = "heavy" if v <= q1 else ("medium" if v <= q2 else "light")  # Assign heavy/medium/light
    return items  # Return tagged test item list


def load_test_item(it):  # Load blurred RGB, sharp RGB, and pseudo-GT boxes for one test item
    from .utils import load_pseudo_gt, read_rgb  # Import image and pseudo-GT loaders
    gt = load_pseudo_gt("test", [it["id"]])[int(it["id"])]  # Fetch [G,5] reference boxes
    return read_rgb(it["blur"]), read_rgb(it["sharp"]), gt  # Return (blurred, sharp, gt)
