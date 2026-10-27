"""Figures for the report: qualitative grid, failure cases, training curves, severity plot."""
from __future__ import annotations

import numpy as np

from . import config
from .utils import eval_items, load_json, load_pseudo_gt, read_rgb


def add_args(p):
    p.add_argument("--kind", choices=["qualitative", "failures", "curves", "severity"], default="qualitative")
    p.add_argument("--split", default="test")
    p.add_argument("--methods", nargs="+", default=["blurred", "unsharp", "nafnet16_l1", "deblurdet", "sharp"])
    p.add_argument("--method", default="deblurdet", help="failures: the model to analyse")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--ids", type=int, nargs="+", default=None)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--det-weights", default="yolov8s.pt")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--perturb", default="none")


def _grid(ids, methods, split, args, title, fname):
    import matplotlib
    matplotlib.use("Agg")
    import cv2
    import matplotlib.pyplot as plt
    from .detect import draw_boxes, load_yolo, predict_boxes
    from .methods import build_processor
    from .utils import get_device

    device = get_device()
    det = load_yolo(args.det_weights)
    procs = {m: build_processor(m, device, args.tile, 32) for m in methods}
    by_id = {int(it["id"]): it for it in eval_items(split)}
    fig, axes = plt.subplots(len(ids), len(methods), figsize=(3.6 * len(methods), 2.3 * len(ids)), squeeze=False)
    for r, i in enumerate(ids):
        blur, sharp = read_rgb(by_id[i]["blur"]), read_rgb(by_id[i]["sharp"])
        for c, m in enumerate(methods):
            img = procs[m].fn(sharp if m == "sharp" else blur)
            d = predict_boxes(det, [img], conf=args.conf, iou=0.7)[0]
            shown = draw_boxes(img, d, det.names, args.conf)
            shown = cv2.resize(shown, (640, int(640 * shown.shape[0] / shown.shape[1])), interpolation=cv2.INTER_AREA)
            ax = axes[r][c]
            ax.imshow(shown)
            ax.axis("off")
            ax.set_title(f"{m}  ({int((d[:, 4] >= args.conf).sum())} det)" if r == 0 else
                         f"{int((d[:, 4] >= args.conf).sum())} det", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out = config.results_dir() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / fname, dpi=130)
    print(f"saved {out / fname}")


def run(args):
    out = config.results_dir() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.kind == "qualitative":
        items = eval_items(args.split)
        ids = args.ids or [int(items[i]["id"]) for i in np.linspace(0, len(items) - 1, args.n).astype(int)]
        _grid(ids, args.methods, args.split, args, "Qualitative comparison (detections at conf >= %.2f)" % args.conf,
              "qualitative.png")
    elif args.kind == "failures":
        from .detect import match_image
        from .evaluate import results_subdir
        rdir = results_subdir(args.split, args.perturb)
        ids_all = [int(it["id"]) for it in eval_items(args.split)]
        gts = load_pseudo_gt(args.split, ids_all)

        def tp_counts(m):
            res = {r["id"]: r for r in load_json(rdir / f"{m}.json")["images"]}
            o = {}
            for i, r in res.items():
                p = np.array(r["preds"], np.float32).reshape(-1, 6)
                tp = match_image(p, gts[i])[:, 0] & (p[:, 4] >= args.conf) if len(p) else np.zeros(0, bool)
                o[i] = (int(tp.sum()), r.get("psnr", 0.0))
            return o
        a, b = tp_counts("blurred"), tp_counts(args.method)
        loss = sorted(a, key=lambda i: (b[i][0] - a[i][0], b[i][1]))[: args.n]
        _grid(loss, ["blurred", args.method, "sharp"], args.split, args,
              f"Failure cases: images where {args.method} finds the fewest correct objects vs. blurred", "failures.png")
    elif args.kind == "curves":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for d in sorted(config.runs_dir().glob("*/log.csv")):
            df = pd.read_csv(d)
            ax[0].plot(df.epoch, df.l1, label=d.parent.name)
            ax[1].plot(df.epoch, df.val_psnr, label=d.parent.name)
        ax[0].set(title="train L1 loss", xlabel="epoch")
        ax[1].set(title="validation PSNR (dB)", xlabel="epoch")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "curves.png", dpi=130)
        print(f"saved {out / 'curves.png'}")
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        from .evaluate import results_subdir
        df = pd.read_csv(results_subdir(args.split, args.perturb) / "summary.csv")
        subs = ["heavy blur (lowest PSNR third)", "medium blur", "light blur (highest PSNR third)"]
        meths = [m for m in args.methods if m in set(df.method)]
        w = 0.8 / len(meths)
        fig, ax = plt.subplots(figsize=(9, 4))
        for k, m in enumerate(meths):
            v = [float(df[(df.subset == s) & (df.method == m)]["mAP50"].iloc[0]) for s in subs]
            ax.bar(np.arange(3) + k * w, v, w, label=m)
        ax.set_xticks(np.arange(3) + 0.4 - w / 2)
        ax.set_xticklabels(["heavy", "medium", "light"])
        ax.set(ylabel="mAP@0.5 vs pseudo-GT", title="Detection by blur severity")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "severity.png", dpi=130)
        print(f"saved {out / 'severity.png'}")
