"""Phase 9: local Gradio demo - blurred vs deblurred, with detections."""
from __future__ import annotations

import cv2
import numpy as np


def add_args(p):
    p.add_argument("--ckpt", required=True, help="e.g. runs/deblurdet/best.pt")
    p.add_argument("--det-weights", default="yolov8s.pt")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")


def run(args):
    import gradio as gr
    from .detect import draw_boxes, load_yolo, predict_boxes
    from .methods import load_checkpoint
    from .restore import restore_image
    from .utils import get_device

    device = get_device()
    model, _ = load_checkpoint(args.ckpt, device)
    det = load_yolo(args.det_weights)

    def process(img, conf, max_side):
        if img is None:
            return None, None, None, "Upload an image."
        img = np.asarray(img)[..., :3].astype(np.uint8)
        h, w = img.shape[:2]
        if max_side and max(h, w) > max_side:
            s = max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        res = restore_image(model, img, device, args.tile, 32)
        d_in, d_out = predict_boxes(det, [img, res], conf=conf, iou=0.7)
        n_in, n_out = int((d_in[:, 4] >= conf).sum()), int((d_out[:, 4] >= conf).sum())
        txt = f"Objects detected at conf >= {conf:.2f}:  blurred = {n_in}   |   deblurred = {n_out}"
        txt += "\nNote: restoration can invent detail; treat detections on the deblurred image as assistive only."
        return res, draw_boxes(img, d_in, det.names, conf), draw_boxes(res, d_out, det.names, conf), txt

    with gr.Blocks(title="DeblurDet demo") as demo:
        gr.Markdown("# DeblurDet - detection-aware motion deblurring\nUpload a motion-blurred photo.")
        inp = gr.Image(type="numpy", label="Blurred photo")
        with gr.Row():
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detection confidence")
            ms = gr.Slider(0, 2048, value=1280, step=64, label="Max long side (0 = original)")
        btn = gr.Button("Deblur + detect", variant="primary")
        out_img = gr.Image(label="Deblurred")
        with gr.Row():
            d1 = gr.Image(label="Detections - blurred")
            d2 = gr.Image(label="Detections - deblurred")
        info = gr.Textbox(label="Summary", lines=3)
        btn.click(process, [inp, conf, ms], [out_img, d1, d2, info])
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
