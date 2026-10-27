"""Phase 5: training (mixed precision, gradient accumulation, optional detection-aware loss)."""
from __future__ import annotations

import argparse
import csv
import math
import time

from . import config
from .utils import atomic_torch_save, load_items, save_json, set_seed


def add_args(p):
    a = p.add_argument
    a("--name", required=True, help="run name -> runs/<name>/")
    a("--arch", choices=["nafnet", "unet"], default="nafnet")
    a("--width", type=int, default=None, help="default: 16 (nafnet) / 32 (unet)")
    a("--lambda-f", type=float, default=0.0, help="weight of FFT-amplitude loss (0 = off)")
    a("--lambda-d", type=float, default=0.0, help="weight of detection-aware feature loss (0 = off)")
    a("--det-weights", default="yolov8n.pt")
    a("--det-layers", type=int, nargs="+", default=[4, 6, 9], help="YOLO layer indices used for the feature loss")
    a("--epochs", type=int, default=30)
    a("--batch-size", type=int, default=4, help="crops per micro-batch")
    a("--accum", type=int, default=4, help="gradient accumulation (effective batch = batch-size * accum)")
    a("--crop", type=int, default=256)
    a("--crops-per-image", type=int, default=2)
    a("--lr", type=float, default=2e-4)
    a("--min-lr", type=float, default=1e-6)
    a("--weight-decay", type=float, default=1e-4)
    a("--warmup-steps", type=int, default=100, help="optimizer steps")
    a("--grad-clip", type=float, default=1.0)
    a("--workers", type=int, default=2)
    a("--seed", type=int, default=42)
    a("--amp", action=argparse.BooleanOptionalAction, default=True)
    a("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    a("--val-every", type=int, default=1)
    a("--val-n", type=int, default=48, help="number of val images used for checkpoint selection")
    a("--val-tile", type=int, default=512)
    a("--resume", action="store_true")
    a("--pilot", action="store_true", help="short timing run (200 iters, no checkpoints) - use before a real run")
    a("--max-iters", type=int, default=0, help="stop after N micro-iterations (0 = off)")
    a("--time-budget-min", type=float, default=60.0, help="used by --pilot to suggest an epoch count")


def run(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from .dataset import PairCropDataset, collate_crops, worker_init
    from .losses import DetectionFeatureLoss, FFTAmplitudeLoss
    from .models import build_model, count_params, make_cfg
    from .restore import mean_val_psnr

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[warn] CUDA not available - training on CPU will be very slow")
    torch.backends.cudnn.benchmark = True

    name = args.name + ("_pilot" if args.pilot else "")
    run_dir = config.runs_dir() / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        args.max_iters = args.max_iters or 200

    train_items, val_items = load_items("train"), load_items("val")
    if len(val_items) > args.val_n:
        idx = np.linspace(0, len(val_items) - 1, args.val_n).astype(int)
        val_items = [val_items[i] for i in idx]

    cfg = make_cfg(args.arch, args.width)
    model = build_model(cfg).to(device)
    n_params = count_params(model)
    print(f"model {cfg['arch']} width {cfg['width']}: {n_params / 1e6:.2f} M params")

    fft_loss = FFTAmplitudeLoss() if args.lambda_f > 0 else None
    det_loss = (DetectionFeatureLoss(args.det_weights, args.det_layers, device) if args.lambda_d > 0 else None)

    ds = PairCropDataset(train_items, args.crop, args.crops_per_image)
    imgs_per_batch = max(1, args.batch_size // args.crops_per_image)
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", worker_init_fn=worker_init)
    if args.workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(ds, batch_size=imgs_per_batch, shuffle=True, drop_last=True,
                        collate_fn=collate_crops, **kw)
    iters_per_epoch = len(loader)
    steps_per_epoch = math.ceil(iters_per_epoch / args.accum)
    total_steps = args.epochs * steps_per_epoch
    print(f"{len(train_items)} train pairs | {iters_per_epoch} micro-iters/epoch "
          f"({imgs_per_batch * args.crops_per_image} crops each) | {steps_per_epoch} optimizer steps/epoch | "
          f"effective batch {imgs_per_batch * args.crops_per_image * args.accum}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    floor = args.min_lr / args.lr

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        prog = min((step - args.warmup_steps) / max(1, total_steps - args.warmup_steps), 1.0)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    start_epoch, best_psnr = 0, -1.0
    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_psnr = ck["epoch"] + 1, ck["best_psnr"]
        print(f"resumed from epoch {start_epoch} (best val PSNR {best_psnr:.3f})")

    log_path = run_dir / "log.csv"
    if not (args.resume and log_path.exists()):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "loss", "l1", "fft", "det", "val_psnr", "lr", "minutes"])
    save_json({**vars(args), "cfg": cfg, "params_m": n_params / 1e6}, run_dir / "config.json")

    t_start, it_global, stop = time.time(), 0, False
    timing_t0 = None
    for epoch in range(start_epoch, args.epochs):
        model.train()
        sums = torch.zeros(4, device=device)
        n_it, micro = 0, 0
        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False)
        for blur, sharp in pbar:
            blur = blur.to(device, non_blocking=True).float().div_(255)
            sharp = sharp.to(device, non_blocking=True).float().div_(255)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(blur)
            l1 = F.l1_loss(out.float(), sharp)
            loss = l1
            lf = ld = torch.zeros((), device=device)
            if fft_loss is not None:
                lf = fft_loss(out, sharp)
                loss = loss + args.lambda_f * lf
            if det_loss is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    ld = det_loss(out, sharp)
                loss = loss + args.lambda_d * ld
            scaler.scale(loss / args.accum).backward()
            micro += 1
            it_global += 1
            n_it += 1
            sums += torch.stack([loss.detach(), l1.detach(), lf.detach(), ld.detach()]).float()

            if micro % args.accum == 0 or n_it == iters_per_epoch:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                elif torch.isfinite(gn):
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if n_it % 25 == 0:
                s = (sums / n_it).tolist()
                pbar.set_postfix(loss=f"{s[0]:.4f}", l1=f"{s[1]:.4f}")
            if it_global == 20:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing_t0 = time.time()
            if args.max_iters and it_global >= args.max_iters:
                stop = True
                break
        mean = (sums / max(n_it, 1)).tolist()

        val_psnr = float("nan")
        if not args.pilot and ((epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs):
            model.eval()
            val_psnr = mean_val_psnr(model, val_items, device, args.val_tile, 32, use_amp, amp_dtype)
            model.train()
        minutes = (time.time() - t_start) / 60
        lr_now = opt.param_groups[0]["lr"]
        print(f"epoch {epoch + 1:3d}/{args.epochs} loss {mean[0]:.4f} (l1 {mean[1]:.4f} fft {mean[2]:.4f} "
              f"det {mean[3]:.4f}) val PSNR {val_psnr:.3f} lr {lr_now:.2e} [{minutes:.1f} min]")
        if args.pilot:
            if stop:
                break
            continue
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, *[round(m, 5) for m in mean], round(val_psnr, 4), lr_now, round(minutes, 2)])

        ck = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_psnr": val_psnr,
              "best_psnr": max(best_psnr, val_psnr if val_psnr == val_psnr else -1),
              "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}
        atomic_torch_save(ck, last_path)
        if val_psnr == val_psnr and val_psnr > best_psnr:
            best_psnr = val_psnr
            atomic_torch_save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_psnr": val_psnr},
                              run_dir / "best.pt")
            print(f"           ** new best (val PSNR {best_psnr:.3f}) -> best.pt")
        if stop:
            break

    if args.pilot or (stop and args.max_iters):
        if timing_t0 is not None and it_global > 20:
            spi = (time.time() - timing_t0) / (it_global - 20)
            per_epoch = spi * iters_per_epoch / 60
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
            print(f"\n[pilot] {spi:.3f} s/iter | ~{per_epoch:.1f} min/epoch (training only) | peak VRAM {peak:.2f} GiB")
            print(f"[pilot] for a {args.time_budget_min:.0f}-minute run use about --epochs "
                  f"{max(1, int(args.time_budget_min / (per_epoch * 1.1)))}")
        if args.pilot:
            return
    save_json({**vars(args), "cfg": cfg, "params_m": n_params / 1e6, "best_val_psnr": best_psnr,
               "train_minutes": (time.time() - t_start) / 60,
               "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == "cuda" else 0},
              run_dir / "config.json")
    (run_dir / "DONE").write_text("ok")
    print(f"finished. best val PSNR {best_psnr:.3f} dB -> {run_dir / 'best.pt'}")
