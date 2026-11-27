"""Phase 9: local Gradio demo - blurred vs deblurred, with detections."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import cv2  # Import OpenCV for optional image downscaling
import numpy as np  # Import NumPy for array conversion


def add_args(p):  # Register CLI flags for launching the Gradio demo
    p.add_argument("--ckpt", required=True, help="e.g. runs/deblurdet/best.pt")  # Path to restoration checkpoint
    p.add_argument("--det-weights", default="yolov8s.pt")  # YOLO weights for detection comparison
    p.add_argument("--tile", type=int, default=512)  # Inference tile size
    p.add_argument("--port", type=int, default=7860)  # Local Gradio server port
    p.add_argument("--share", action="store_true")  # Optional public Gradio tunnel flag


def run(args):  # Load models, build Gradio UI, and launch local web server
    import gradio as gr  # Import Gradio lazily
    from .detect import draw_boxes, load_yolo, predict_boxes  # Import detector helpers
    from .methods import load_checkpoint  # Import restoration checkpoint loader
    from .restore import restore_image  # Import tiled image restoration helper
    from .utils import get_device  # Import device selector

    device = get_device()  # Select CUDA GPU if available else CPU
    model, _ = load_checkpoint(args.ckpt, device)  # Load restoration model onto device
    det = load_yolo(args.det_weights)  # Load YOLO object detector

    def process(img, conf, max_side):  # Gradio callback: resize, deblur, run detector, and format outputs
        if img is None:  # Handle empty upload
            return None, None, None, "Upload an image."  # Prompt user to upload an image
        img = np.asarray(img)[..., :3].astype(np.uint8)  # Ensure 3-channel uint8 RGB array
        h, w = img.shape[:2]  # Read input height and width
        if max_side and max(h, w) > max_side:  # Downscale image if longer side exceeds max_side
            s = max_side / max(h, w)  # Compute uniform scaling factor
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)  # Resize input image
        res = restore_image(model, img, device, args.tile, 32)  # Deblur image using tiled inference
        d_in, d_out = predict_boxes(det, [img, res], conf=conf, iou=0.7)  # Run detector on blurred and restored images
        n_in, n_out = int((d_in[:, 4] >= conf).sum()), int((d_out[:, 4] >= conf).sum())  # Count detections above conf
        txt = f"Objects detected at conf >= {conf:.2f}:  blurred = {n_in}   |   deblurred = {n_out}"  # Format count summary
        txt += "\nNote: restoration can invent detail; treat detections on the deblurred image as assistive only."  # Add caveat
        return res, draw_boxes(img, d_in, det.names, conf), draw_boxes(res, d_out, det.names, conf), txt  # Return images + text

    with gr.Blocks(title="DeblurDet demo") as demo:  # Build Gradio interface layout
        gr.Markdown("# DeblurDet - detection-aware motion deblurring\nUpload a motion-blurred photo.")  # Header markdown
        inp = gr.Image(type="numpy", label="Blurred photo")  # Image upload widget
        with gr.Row():  # Place slider controls side-by-side
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detection confidence")  # Confidence slider
            ms = gr.Slider(0, 2048, value=1280, step=64, label="Max long side (0 = original)")  # Max resolution slider
        btn = gr.Button("Deblur + detect", variant="primary")  # Action button
        out_img = gr.Image(label="Deblurred")  # Restored image output panel
        with gr.Row():  # Place detection comparison panels side-by-side
            d1 = gr.Image(label="Detections - blurred")  # Blurred detections output
            d2 = gr.Image(label="Detections - deblurred")  # Deblurred detections output
        info = gr.Textbox(label="Summary", lines=3)  # Text summary output
        btn.click(process, [inp, conf, ms], [out_img, d1, d2, info])  # Wire button click to process() callback
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)  # Start Gradio HTTP server
