"""Logic behind the Streamlit demo (no Streamlit imports, so it can be tested on its own)."""
from __future__ import annotations

import hashlib
import io
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

RUN_LABELS = {
    "deblurdet": "DeblurDet (ours: NAFNet-16, L1+FFT+det.)",
    "nafnet16_l1": "NAFNet-16 (ours, L1 only)",
    "unet_l1": "Small U-Net (ours, L1)",
    "abl_ld010": "DeblurDet, lambda_d = 0.1 (ours)",
    "abl_w24": "DeblurDet, width 24 (ours)",
    "ld050": "DeblurDet, lambda_d = 0.5 (ours)",
    "ld100": "DeblurDet, lambda_d = 1.0 (ours)",
    "abl_no_det": "NAFNet-16, L1+FFT (ours)",
    "abl_no_freq": "NAFNet-16, L1+det. (ours)",
    "abl_ld001": "DeblurDet, lambda_d = 0.01 (ours)",
}
RUN_ORDER = ["deblurdet", "nafnet16_l1", "unet_l1", "abl_ld010", "abl_w24", "ld050", "ld100", "abl_no_det", "abl_no_freq", "abl_ld001"]
HIDE_RUNS = {"probe"}
DET_LABELS = {"ft_blurred": "YOLOv8s fine-tuned on blurred (ours, seed 0)", "ft_blurred_s1": "YOLOv8s fine-tuned on blurred (ours, seed 1)",
              "ft_sharp": "YOLOv8s fine-tuned on sharp (control)"}
CONF_FLOOR = 0.05  # detections are computed once at this confidence; the slider only filters


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    kind: str  # original | run | pretrained | classical


@dataclass(frozen=True)
class DetectorSpec:
    key: str
    label: str
    weights: str


def list_variants() -> list[Variant]:
    from . import pretrained
    from .methods import available_runs
    out = [Variant("original", "Original (blurred input)", "original")]
    runs = [r for r in available_runs() if r not in HIDE_RUNS]
    runs.sort(key=lambda r: (RUN_ORDER.index(r) if r in RUN_ORDER else len(RUN_ORDER), r))
    out += [Variant(r, RUN_LABELS.get(r, r), "run") for r in runs]
    out += [Variant(k, pretrained.SPECS[k]["label"], "pretrained") for k in pretrained.available()]
    out += [Variant("unsharp", "Unsharp mask (classical)", "classical"), Variant("wiener", "Wiener deconvolution (classical)", "classical")]
    return out


def list_detectors() -> list[DetectorSpec]:
    out = [DetectorSpec("base", "Off-the-shelf YOLOv8s", "yolov8s.pt")]
    d = config.runs_dir() / "yolo_ft"
    if d.exists():
        for p in sorted(d.iterdir()):
            w = p / "weights" / "best.pt"
            if w.exists():
                out.append(DetectorSpec(p.name, DET_LABELS.get(p.name, p.name), str(w)))
    return out


# ------------------------------------------------------------------ engine
class Engine:
    """Holds loaded models and small caches, so that sliders and re-runs are instant."""

    def __init__(self, tile: int = 512, overlap: int = 32, max_cache: int = 96):
        from .utils import get_device
        self.device = get_device()
        self.tile, self.overlap, self.max_cache = tile, overlap, max_cache
        self._models, self._dets = {}, {}
        self._rc, self._dc = OrderedDict(), OrderedDict()
        self._blur_ref = None

    # -- helpers
    @staticmethod
    def digest(img: np.ndarray) -> str:
        return hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=12).hexdigest()

    def _put(self, cache, key, val):
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > self.max_cache:
            cache.popitem(last=False)
        return val

    def gpu_info(self) -> str:
        import torch
        if self.device.type != "cuda":
            return "CPU (no CUDA GPU found)"
        p = torch.cuda.get_device_properties(0)
        used = torch.cuda.memory_allocated() / 2 ** 30
        return f"{p.name} · {p.total_memory / 2 ** 30:.1f} GiB · in use by models {used:.2f} GiB"

    # -- restoration
    def _model(self, v: Variant):
        if v.key not in self._models:
            from .methods import load_model_any
            self._models[v.key] = load_model_any(v.key, self.device)[0]
        return self._models[v.key]

    def restore(self, img: np.ndarray, v: Variant):
        """-> (restored uint8 RGB image, milliseconds). Results are cached per image / variant / tile size."""
        if v.kind == "original":
            return img, 0.0
        key = (self.digest(img), v.key, self.tile)
        if key in self._rc:
            return self._rc[key]
        t0 = time.perf_counter()
        if v.kind == "classical":
            from .classical import unsharp_mask, wiener_deblur
            out = unsharp_mask(img) if v.key == "unsharp" else wiener_deblur(img)
        else:
            from .restore import restore_image
            out = restore_image(self._model(v), img, self.device, self.tile, self.overlap)
            if self.device.type == "cuda":
                import torch
                torch.cuda.synchronize()
        return self._put(self._rc, key, (out, (time.perf_counter() - t0) * 1000))

    # -- detection
    def _detector(self, spec: DetectorSpec):
        if spec.key not in self._dets:
            from .detect import load_yolo
            self._dets[spec.key] = load_yolo(spec.weights)
        return self._dets[spec.key]

    def names(self, spec: DetectorSpec) -> dict:
        return {int(k): v for k, v in self._detector(spec).names.items()}

    def detect(self, img: np.ndarray, spec: DetectorSpec) -> np.ndarray:
        """-> [N,6] (x1,y1,x2,y2 normalised, conf, cls) with conf >= CONF_FLOOR, cached."""
        key = (self.digest(img), spec.key)
        if key in self._dc:
            return self._dc[key]
        from .detect import predict_boxes
        d = predict_boxes(self._detector(spec), [img], imgsz=640, conf=CONF_FLOOR, iou=0.7, max_det=100)[0]
        return self._put(self._dc, key, d)

    # -- blur meter
    def blur_reference(self):
        """Laplacian-sharpness scores of up to 60 blurred and 60 sharp test frames (None if the data is not available)."""
        if self._blur_ref is None:
            try:
                from .utils import load_items, read_rgb
                items = load_items("test")
                idx = np.linspace(0, len(items) - 1, min(60, len(items))).astype(int)
                b = [sharpness_score(read_rgb(items[i]["blur"])) for i in idx]
                s = [sharpness_score(read_rgb(items[i]["sharp"])) for i in idx]
                self._blur_ref = (np.array(b), np.array(s))
            except (Exception, SystemExit):
                self._blur_ref = False
        return self._blur_ref or None


# ------------------------------------------------------------------ images
def sharpness_score(img: np.ndarray) -> float:
    """log10 of the variance of the Laplacian at 640 px long side (lower = blurrier)."""
    h, w = img.shape[:2]
    s = 640 / max(h, w)
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return float(np.log10(cv2.Laplacian(g, cv2.CV_64F).var() + 1e-9))


def blur_verdict(score: float, ref):
    """Compare with the reference distributions -> (text, is_blurry)."""
    if ref is None:
        return "no reference data available", None
    b, s = ref
    thr = (np.median(b) + np.median(s)) / 2
    pb = float((b < score).mean() * 100)
    ps = float((s < score).mean() * 100)
    blurry = bool(score < thr)
    return (f"sharper than {pb:.0f}% of the blurred and {ps:.0f}% of the sharp test frames", blurry)


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def decode_image(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("cannot decode this image")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def motion_blur(img: np.ndarray, length: int, angle: float) -> np.ndarray:
    from .classical import motion_psf
    length = max(3, int(length) | 1)
    k = motion_psf(length, float(angle))
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def change_stats(orig: np.ndarray, restored: np.ndarray):
    from .utils import psnr_u8
    diff = np.abs(orig.astype(np.float32) - restored.astype(np.float32))
    return float(diff.mean()), psnr_u8(restored, orig)


def heatmap(orig: np.ndarray, restored: np.ndarray, gain: float = 10.0) -> np.ndarray:
    d = np.abs(orig.astype(np.float32) - restored.astype(np.float32)).mean(2) * gain
    c = cv2.applyColorMap(np.clip(d, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(c, cv2.COLOR_BGR2RGB)


def quality_vs(sharp: np.ndarray, img: np.ndarray):
    from skimage.metrics import structural_similarity
    from .utils import psnr_u8
    if sharp.shape != img.shape:
        return float("nan"), float("nan")
    return psnr_u8(img, sharp), float(structural_similarity(img, sharp, channel_axis=2, data_range=255))


# ------------------------------------------------------------------ detections
def filter_dets(d: np.ndarray, conf: float) -> np.ndarray:
    return d[d[:, 4] >= conf] if len(d) else d


def only_in(a: np.ndarray, b: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Boolean mask over rows of `a`: True if no box of `b` with the same class overlaps it by IoU >= iou_thr."""
    from .detect import box_iou
    if len(a) == 0:
        return np.zeros(0, bool)
    if len(b) == 0:
        return np.ones(len(a), bool)
    iou = box_iou(a[:, :4], b[:, :4]) * (a[:, 5:6] == b[None, :, 5])
    return iou.max(1) < iou_thr


def score_reference(dets: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5) -> dict:
    """Greedy matching of detections (descending confidence) to reference boxes gt=[G,5] (cls,x1,y1,x2,y2)."""
    from .detect import box_iou
    total = len(gt)
    if total == 0 or len(dets) == 0:
        return dict(found=0, total=total, extra=len(dets), recall=0.0)
    iou = box_iou(dets[:, :4], gt[:, 1:5]) * (dets[:, 5:6] == gt[None, :, 0])
    used, matched = np.zeros(total, bool), 0
    for i in np.argsort(-dets[:, 4]):
        c = np.where(used, -1.0, iou[i])
        j = int(c.argmax())
        if c[j] >= iou_thr:
            used[j] = True
            matched += 1
    return dict(found=int(used.sum()), total=total, extra=len(dets) - matched, recall=float(used.sum()) / total)


def _color(k: int):
    hsv = np.uint8([[[(int(k) * 37) % 180, 230, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])


def draw(img: np.ndarray, dets: np.ndarray, names: dict, highlight=None, labels: bool = True) -> np.ndarray:
    """Draw boxes with 'class conf' labels. Rows with highlight=True are drawn thick in magenta and tagged NEW."""
    out = np.ascontiguousarray(img.copy())
    h, w = out.shape[:2]
    th = max(2, w // 330)
    fs = max(0.45, w / 1700)
    for i, (x1, y1, x2, y2, c, k) in enumerate(dets):
        hl = highlight is not None and len(highlight) > i and bool(highlight[i])
        col = (255, 0, 200) if hl else _color(k)
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, col, th * (2 if hl else 1))
        if labels:
            txt = f"{'NEW ' if hl else ''}{names.get(int(k), int(k))} {c:.2f}"
            (tw, tt), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, th // 2))
            y0 = max(p1[1], tt + 4)
            cv2.rectangle(out, (p1[0], y0 - tt - 4), (p1[0] + tw + 4, y0 + 2), col, -1)
            cv2.putText(out, txt, (p1[0] + 2, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, th // 2), cv2.LINE_AA)
    return out


def draw_reference(img: np.ndarray, gt: np.ndarray, names: dict) -> np.ndarray:
    d = np.concatenate([gt[:, 1:5], np.ones((len(gt), 1)), gt[:, :1]], 1) if len(gt) else np.zeros((0, 6))
    return draw(img, d, names, labels=False)


def det_table(dets: np.ndarray, names: dict, highlight=None):
    import pandas as pd
    rows = []
    for i, (x1, y1, x2, y2, c, k) in enumerate(dets):
        rows.append({"class": names.get(int(k), int(k)), "confidence": round(float(c), 3),
                     "box size (% of image)": round(float((x2 - x1) * (y2 - y1)) * 100, 2),
                     "new vs off-the-shelf": "yes" if (highlight is not None and len(highlight) > i and highlight[i]) else ""})
    df = pd.DataFrame(rows, columns=["class", "confidence", "box size (% of image)", "new vs off-the-shelf"])
    return df.sort_values("confidence", ascending=False).reset_index(drop=True) if len(df) else df


def to_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def make_zip(files: dict) -> bytes:
    """files: name -> RGB image (png) or str/bytes."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
        for name, v in files.items():
            z.writestr(name, to_png(v) if isinstance(v, np.ndarray) else v)
    return bio.getvalue()


# ------------------------------------------------------------------ test-set browser
def test_items():
    """Evaluation items of the test split with a tercile label (heavy / medium / light blur)."""
    from .utils import eval_items
    items = eval_items("test")
    bp = np.array([it["blur_psnr"] for it in items])
    q1, q2 = np.quantile(bp, [1 / 3, 2 / 3])
    for it, v in zip(items, bp):
        it["tercile"] = "heavy" if v <= q1 else ("medium" if v <= q2 else "light")
    return items


def load_test_item(it):
    from .utils import load_pseudo_gt, read_rgb
    gt = load_pseudo_gt("test", [it["id"]])[int(it["id"])]
    return read_rgb(it["blur"]), read_rgb(it["sharp"]), gt
