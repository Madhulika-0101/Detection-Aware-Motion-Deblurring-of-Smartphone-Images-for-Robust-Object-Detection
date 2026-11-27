"""Detector helpers and a self-contained COCO-style mAP / recall implementation."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import numpy as np  # Import NumPy for vectorized IoU and precision-recall calculations

IOU_THRS = np.linspace(0.5, 0.95, 10)  # 10 COCO IoU thresholds from 0.50 to 0.95 step 0.05


# ------------------------------------------------------------------ YOLO
def load_yolo(weights: str):  # Load an Ultralytics YOLO detector model from weights path/name
    from ultralytics import YOLO  # Import Ultralytics YOLO lazily
    return YOLO(weights)  # Instantiate and return YOLO model


def _dev():  # Choose Ultralytics device identifier (GPU 0 or CPU)
    import torch  # Import PyTorch lazily
    return 0 if torch.cuda.is_available() else "cpu"  # Return CUDA device 0 if available else 'cpu'


def predict_boxes(model, imgs_rgb, imgsz=640, conf=0.001, iou=0.7, max_det=100):  # Run YOLO batch inference
    """-> list of float32 arrays [N,6] = (x1,y1,x2,y2 normalised, conf, cls), sorted by conf desc."""
    device = _dev()  # Select inference device
    bgr = [np.ascontiguousarray(im[..., ::-1]) for im in imgs_rgb]  # Convert RGB images to contiguous BGR for Ultralytics
    res = model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,  # Run YOLO prediction with NMS
                        device=device, verbose=False)  # Suppress per-batch stdout logging
    out = []  # Collect normalized detection arrays per image
    for r in res:  # Iterate over Ultralytics Result objects
        b = r.boxes  # Access detected bounding boxes container
        if b is None or len(b) == 0:  # Handle images with zero detections
            out.append(np.zeros((0, 6), np.float32))  # Append empty [0, 6] array
            continue  # Move to next image result
        arr = np.concatenate([b.xyxyn.cpu().numpy(), b.conf.cpu().numpy()[:, None],  # Combine normalized xyxy and conf
                              b.cls.cpu().numpy()[:, None]], 1).astype(np.float32)  # Append class ID column as float32
        out.append(arr[np.argsort(-arr[:, 4], kind="stable")])  # Sort detections descending by confidence
    return out  # Return list of [N, 6] arrays


def draw_boxes(img_rgb, dets, names, conf_thr=0.25):  # Draw bounding boxes and class/confidence labels on RGB image
    import cv2  # Import OpenCV lazily for drawing primitives
    img = np.ascontiguousarray(img_rgb.copy())  # Copy image into contiguous array before drawing
    h, w = img.shape[:2]  # Read image height and width for scaling normalized coordinates
    for x1, y1, x2, y2, c, k in dets:  # Loop over detections
        if c < conf_thr:  # Skip boxes below confidence threshold
            continue  # Continue to next detection
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))  # Convert normalized corners to pixel coordinates
        hsv = np.uint8([[[(int(k) * 37) % 180, 230, 255]]])  # Generate deterministic HSV color per class ID
        col = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])  # Convert HSV color to RGB tuple
        cv2.rectangle(img, p1, p2, col, max(3, w // 250))  # Draw bounding box rectangle
        label = f"{names.get(int(k), int(k))} {c:.2f}"  # Format 'class_name conf' label text
        cv2.putText(img, label, (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,  # Draw label above box
                    max(0.6, w / 800), col, max(2, w // 400), cv2.LINE_AA)  # Scale font size and thickness to image width
    return img  # Return annotated RGB image


# ------------------------------------------------------------------ metrics
def box_iou(a, b):  # Compute pairwise Intersection-over-Union between two xyxy box sets
    """a [N,4], b [M,4] xyxy -> [N,M]. (IoU is invariant to per-axis scaling, so normalised boxes are fine.)"""
    if len(a) == 0 or len(b) == 0:  # Return zero matrix when either box set is empty
        return np.zeros((len(a), len(b)), np.float32)  # Empty IoU matrix [N, M]
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])  # Intersection left x
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])  # Intersection top y
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])  # Intersection right x
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])  # Intersection bottom y
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)  # Compute intersection areas
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])  # Compute areas of boxes in a
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # Compute areas of boxes in b
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)  # Return IoU matrix avoiding zero division


def match_image(pred, gt):  # Greedily match predictions to ground-truth boxes across all 10 COCO IoU thresholds
    """pred [P,6] sorted by conf desc; gt [G,5]=(cls,x1,y1,x2,y2). -> tp bool [P,10] (COCO greedy matching)."""
    P = len(pred)  # Number of predicted boxes
    tp = np.zeros((P, len(IOU_THRS)), bool)  # True-positive boolean matrix [P, 10]
    if P == 0 or len(gt) == 0:  # Return all-False if either predictions or GT are empty
        return tp  # Empty match matrix
    iou = box_iou(pred[:, :4], gt[:, 1:5]) * (pred[:, 5:6] == gt[None, :, 0])  # Zero out IoU where classes differ
    cand_rows = np.where(iou.max(1) >= IOU_THRS[0])[0]  # Pre-filter predictions exceeding lowest IoU threshold 0.50
    for ti, t in enumerate(IOU_THRS):  # Match greedily per IoU threshold
        matched = np.zeros(len(gt), bool)  # Track which GT boxes have already been claimed
        for pi in cand_rows:  # Iterate predictions in descending confidence order
            c = np.where(matched, -1.0, iou[pi])  # Mask already-matched GT boxes
            j = int(c.argmax())  # Find best remaining GT match index
            if c[j] >= t:  # Accept match if IoU meets threshold t
                matched[j] = True  # Mark GT box j as matched
                tp[pi, ti] = True  # Mark prediction pi as true positive at threshold t
    return tp  # Return [P, 10] boolean TP array


def _ap(tp, conf, n_gt):  # Compute 101-point interpolated Average Precision per IoU threshold
    """tp [P,T] -> AP per IoU threshold (101-point interpolation, as COCO)."""
    T = tp.shape[1]  # Number of IoU thresholds
    if len(conf) == 0:  # Return zero AP across all thresholds when there are no predictions
        return np.zeros(T)  # Zero AP vector
    order = np.argsort(-conf, kind="stable")  # Sort predictions across images by descending confidence
    tp = tp[order]  # Reorder TP rows accordingly
    rec_thr = np.linspace(0, 1, 101)  # Define 101 COCO recall interpolation points
    out = np.zeros(T)  # Initialize AP output per IoU threshold
    for t in range(T):  # Compute AP independently for each IoU threshold
        tpc = np.cumsum(tp[:, t])  # Cumulative true positives
        fpc = np.cumsum(~tp[:, t])  # Cumulative false positives
        rec = tpc / n_gt  # Recall curve
        prec = tpc / np.maximum(tpc + fpc, 1e-12)  # Precision curve
        prec = np.maximum.accumulate(prec[::-1])[::-1]  # Enforce monotonically non-increasing precision envelope
        idx = np.searchsorted(rec, rec_thr, side="left")  # Locate precision indices at 101 recall points
        q = np.zeros(101)  # Initialize interpolated precision array
        ok = idx < len(prec)  # Mask recall thresholds reached by the detector
        q[ok] = prec[idx[ok]]  # Sample precision envelope at reachable recall thresholds
        out[t] = q.mean()  # Average across the 101 recall points
    return out  # Return AP vector of length T


def detection_metrics(preds, gts, conf_thr=0.25):  # Compute COCO mAP50, mAP, recall, precision, and FP/img
    """preds: list of [P,6]; gts: list of [G,5] (same order). Returns dict of metrics.

    map50 / map : COCO-style AP over classes present in the reference boxes.
    recall      : fraction of reference boxes matched (IoU>=0.5, same class) by detections with conf>=conf_thr.
    precision, fp_per_img : at the same confidence threshold.
    """
    all_conf, all_cls, all_tp = [], [], []  # Collect per-prediction confidences, classes, and TP flags
    n_gt_cls: dict[int, int] = {}  # Count total ground-truth instances per class
    tp_at, n_pred_at = 0, 0  # Accumulate TP and prediction counts at conf_thr
    for p, g in zip(preds, gts):  # Match each image's predictions against its reference boxes
        tp = match_image(p, g)  # Compute [P, 10] TP matrix for current image
        all_conf.append(p[:, 4])  # Append prediction confidences
        all_cls.append(p[:, 5].astype(int))  # Append predicted class IDs
        all_tp.append(tp)  # Append TP flags
        for c in g[:, 0].astype(int):  # Count ground-truth boxes per class
            n_gt_cls[c] = n_gt_cls.get(c, 0) + 1  # Increment class GT count
        keep = p[:, 4] >= conf_thr  # Filter predictions meeting operating confidence threshold
        tp_at += int(tp[keep, 0].sum())  # Count IoU>=0.5 true positives above conf_thr
        n_pred_at += int(keep.sum())  # Count total predictions above conf_thr
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)  # Flatten all confidences
    cls = np.concatenate(all_cls) if all_cls else np.zeros(0, int)  # Flatten all predicted classes
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, len(IOU_THRS)), bool)  # Stack all TP matrices
    aps = []  # Store [10] AP vectors per present GT class
    for c, n in n_gt_cls.items():  # Evaluate AP for each class present in GT
        m = cls == c  # Mask predictions belonging to class c
        aps.append(_ap(tp[m], conf[m], n))  # Compute class AP across all 10 IoU thresholds
    aps = np.array(aps) if aps else np.zeros((1, len(IOU_THRS)))  # Stack class APs into [C, 10] array
    n_gt = sum(n_gt_cls.values())  # Total ground-truth object count
    return {  # Return aggregated detection metrics dictionary
        "map50": float(aps[:, 0].mean()),  # Mean AP at IoU=0.50 across classes
        "map": float(aps.mean()),  # Mean AP averaged over IoU=0.50:0.95 and classes
        "recall": tp_at / max(n_gt, 1),  # Operating-point recall at conf_thr
        "precision": tp_at / max(n_pred_at, 1),  # Operating-point precision at conf_thr
        "fp_per_img": (n_pred_at - tp_at) / max(len(preds), 1),  # Average false positives per image
        "n_gt": int(n_gt),  # Total ground-truth boxes evaluated
        "n_img": len(preds),  # Total images evaluated
    }  # End metrics dictionary
