"""Detector helpers and a self-contained COCO-style mAP / recall implementation."""
from __future__ import annotations

import numpy as np

IOU_THRS = np.linspace(0.5, 0.95, 10)


# ------------------------------------------------------------------ YOLO
def load_yolo(weights: str):
    from ultralytics import YOLO
    return YOLO(weights)


def _dev():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def predict_boxes(model, imgs_rgb, imgsz=640, conf=0.001, iou=0.7, max_det=100):
    """-> list of float32 arrays [N,6] = (x1,y1,x2,y2 normalised, conf, cls), sorted by conf desc."""
    device = _dev()
    bgr = [np.ascontiguousarray(im[..., ::-1]) for im in imgs_rgb]
    res = model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                        device=device, verbose=False)
    out = []
    for r in res:
        b = r.boxes
        if b is None or len(b) == 0:
            out.append(np.zeros((0, 6), np.float32))
            continue
        arr = np.concatenate([b.xyxyn.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                              b.cls.cpu().numpy()[:, None]], 1).astype(np.float32)
        out.append(arr[np.argsort(-arr[:, 4], kind="stable")])
    return out


def draw_boxes(img_rgb, dets, names, conf_thr=0.25):
    import cv2
    img = np.ascontiguousarray(img_rgb.copy())
    h, w = img.shape[:2]
    for x1, y1, x2, y2, c, k in dets:
        if c < conf_thr:
            continue
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        hsv = np.uint8([[[(int(k) * 37) % 180, 230, 255]]])
        col = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0])
        cv2.rectangle(img, p1, p2, col, max(3, w // 250))
        label = f"{names.get(int(k), int(k))} {c:.2f}"
        cv2.putText(img, label, (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 800), col, max(2, w // 400), cv2.LINE_AA)
    return img


# ------------------------------------------------------------------ metrics
def box_iou(a, b):
    """a [N,4], b [M,4] xyxy -> [N,M]. (IoU is invariant to per-axis scaling, so normalised boxes are fine.)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def match_image(pred, gt):
    """pred [P,6] sorted by conf desc; gt [G,5]=(cls,x1,y1,x2,y2). -> tp bool [P,10] (COCO greedy matching)."""
    P = len(pred)
    tp = np.zeros((P, len(IOU_THRS)), bool)
    if P == 0 or len(gt) == 0:
        return tp
    iou = box_iou(pred[:, :4], gt[:, 1:5]) * (pred[:, 5:6] == gt[None, :, 0])
    cand_rows = np.where(iou.max(1) >= IOU_THRS[0])[0]
    for ti, t in enumerate(IOU_THRS):
        matched = np.zeros(len(gt), bool)
        for pi in cand_rows:
            c = np.where(matched, -1.0, iou[pi])
            j = int(c.argmax())
            if c[j] >= t:
                matched[j] = True
                tp[pi, ti] = True
    return tp


def _ap(tp, conf, n_gt):
    """tp [P,T] -> AP per IoU threshold (101-point interpolation, as COCO)."""
    T = tp.shape[1]
    if len(conf) == 0:
        return np.zeros(T)
    order = np.argsort(-conf, kind="stable")
    tp = tp[order]
    rec_thr = np.linspace(0, 1, 101)
    out = np.zeros(T)
    for t in range(T):
        tpc = np.cumsum(tp[:, t])
        fpc = np.cumsum(~tp[:, t])
        rec = tpc / n_gt
        prec = tpc / np.maximum(tpc + fpc, 1e-12)
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        idx = np.searchsorted(rec, rec_thr, side="left")
        q = np.zeros(101)
        ok = idx < len(prec)
        q[ok] = prec[idx[ok]]
        out[t] = q.mean()
    return out


def detection_metrics(preds, gts, conf_thr=0.25):
    """preds: list of [P,6]; gts: list of [G,5] (same order). Returns dict of metrics.

    map50 / map : COCO-style AP over classes present in the reference boxes.
    recall      : fraction of reference boxes matched (IoU>=0.5, same class) by detections with conf>=conf_thr.
    precision, fp_per_img : at the same confidence threshold.
    """
    all_conf, all_cls, all_tp = [], [], []
    n_gt_cls: dict[int, int] = {}
    tp_at, n_pred_at = 0, 0
    for p, g in zip(preds, gts):
        tp = match_image(p, g)
        all_conf.append(p[:, 4])
        all_cls.append(p[:, 5].astype(int))
        all_tp.append(tp)
        for c in g[:, 0].astype(int):
            n_gt_cls[c] = n_gt_cls.get(c, 0) + 1
        keep = p[:, 4] >= conf_thr
        tp_at += int(tp[keep, 0].sum())
        n_pred_at += int(keep.sum())
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
    cls = np.concatenate(all_cls) if all_cls else np.zeros(0, int)
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, len(IOU_THRS)), bool)
    aps = []
    for c, n in n_gt_cls.items():
        m = cls == c
        aps.append(_ap(tp[m], conf[m], n))
    aps = np.array(aps) if aps else np.zeros((1, len(IOU_THRS)))
    n_gt = sum(n_gt_cls.values())
    return {
        "map50": float(aps[:, 0].mean()),
        "map": float(aps.mean()),
        "recall": tp_at / max(n_gt, 1),
        "precision": tp_at / max(n_pred_at, 1),
        "fp_per_img": (n_pred_at - tp_at) / max(len(preds), 1),
        "n_gt": int(n_gt),
        "n_img": len(preds),
    }
