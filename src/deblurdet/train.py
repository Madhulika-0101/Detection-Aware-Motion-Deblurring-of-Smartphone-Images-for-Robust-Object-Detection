"""Phase 5: training (mixed precision, gradient accumulation, optional detection-aware loss)."""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import argparse  # Import argparse for BooleanOptionalAction flag
import csv  # Import csv to log per-epoch training metrics
import math  # Import math for cosine learning-rate schedule and ceil
import time  # Import time to measure training duration and pilot throughput

from . import config  # Import config to locate run output directories
from .utils import atomic_torch_save, load_items, save_json, set_seed  # Import shared I/O, manifest, and seeding helpers


def add_args(p):  # Register training CLI options on the ArgumentParser
    a = p.add_argument  # Alias add_argument for concise option definitions
    a("--name", required=True, help="run name -> runs/<name>/")  # Experiment run directory name
    a("--arch", choices=["nafnet", "unet"], default="nafnet")  # Restoration backbone architecture
    a("--width", type=int, default=None, help="default: 16 (nafnet) / 32 (unet)")  # Base channel width override
    a("--lambda-f", type=float, default=0.0, help="weight of FFT-amplitude loss (0 = off)")  # Frequency loss weight
    a("--lambda-d", type=float, default=0.0, help="weight of detection-aware feature loss (0 = off)")  # Detection loss weight
    a("--det-weights", default="yolov8n.pt")  # Frozen detector weights used for DetectionFeatureLoss
    a("--det-layers", type=int, nargs="+", default=[4, 6, 9], help="YOLO layer indices used for the feature loss")  # Tapped YOLO layers
    a("--epochs", type=int, default=30)  # Total number of training epochs
    a("--batch-size", type=int, default=4, help="crops per micro-batch")  # Target crops per forward/backward step
    a("--accum", type=int, default=4, help="gradient accumulation (effective batch = batch-size * accum)")  # Accumulation steps
    a("--crop", type=int, default=256)  # Square training crop size in pixels
    a("--crops-per-image", type=int, default=2)  # Random crops sampled per decoded image pair
    a("--lr", type=float, default=2e-4)  # Peak AdamW learning rate
    a("--min-lr", type=float, default=1e-6)  # Cosine decay minimum learning rate
    a("--weight-decay", type=float, default=1e-4)  # AdamW decoupled weight decay
    a("--warmup-steps", type=int, default=100, help="optimizer steps")  # Linear warmup duration in optimizer steps
    a("--grad-clip", type=float, default=1.0)  # Maximum gradient norm for clipping
    a("--workers", type=int, default=2)  # DataLoader worker process count
    a("--seed", type=int, default=42)  # Random seed for reproducibility
    a("--amp", action=argparse.BooleanOptionalAction, default=True)  # Toggle automatic mixed precision
    a("--amp-dtype", choices=["fp16", "bf16"], default="fp16")  # Precision dtype used under AMP
    a("--val-every", type=int, default=1)  # Run validation every N epochs
    a("--val-n", type=int, default=48, help="number of val images used for checkpoint selection")  # Max validation images
    a("--val-tile", type=int, default=512)  # Tile size used during validation inference
    a("--resume", action="store_true")  # Resume training from runs/<name>/last.pt if present
    a("--pilot", action="store_true", help="short timing run (200 iters, no checkpoints) - use before a real run")  # Pilot timing mode
    a("--max-iters", type=int, default=0, help="stop after N micro-iterations (0 = off)")  # Early iteration cap
    a("--time-budget-min", type=float, default=60.0, help="used by --pilot to suggest an epoch count")  # Time budget for epoch estimate


def run(args):  # Execute the model training loop
    import numpy as np  # Import NumPy lazily
    import torch  # Import PyTorch lazily
    import torch.nn.functional as F  # Import functional L1 loss
    from torch.utils.data import DataLoader  # Import PyTorch DataLoader
    from tqdm import tqdm  # Import tqdm for progress bars

    from .dataset import PairCropDataset, collate_crops, worker_init  # Import paired crop dataset helpers
    from .losses import DetectionFeatureLoss, FFTAmplitudeLoss  # Import auxiliary loss modules
    from .models import build_model, count_params, make_cfg  # Import model factory and parameter counter
    from .restore import mean_val_psnr  # Import tiled validation PSNR evaluator

    set_seed(args.seed)  # Fix random seeds across Python, NumPy, and PyTorch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Select CUDA GPU if available else CPU
    if device.type == "cpu":  # Warn user when falling back to slow CPU training
        print("[warn] CUDA not available - training on CPU will be very slow")  # Print CPU fallback warning
    torch.backends.cudnn.benchmark = True  # Enable cuDNN autotuner for fixed crop sizes

    name = args.name + ("_pilot" if args.pilot else "")  # Append _pilot suffix for timing-only runs
    run_dir = config.runs_dir() / name  # Resolve output directory for this run
    run_dir.mkdir(parents=True, exist_ok=True)  # Ensure run directory exists
    if args.pilot:  # Apply default 200-iteration limit in pilot mode
        args.max_iters = args.max_iters or 200  # Keep explicit max_iters or default to 200

    train_items, val_items = load_items("train"), load_items("val")  # Load train and validation item lists
    if len(val_items) > args.val_n:  # Subsample validation set uniformly if larger than val_n
        idx = np.linspace(0, len(val_items) - 1, args.val_n).astype(int)  # Choose evenly spaced indices
        val_items = [val_items[i] for i in idx]  # Subset validation items

    cfg = make_cfg(args.arch, args.width)  # Construct model architecture configuration
    model = build_model(cfg).to(device)  # Instantiate restoration model and move to device
    n_params = count_params(model)  # Count total trainable parameters
    print(f"model {cfg['arch']} width {cfg['width']}: {n_params / 1e6:.2f} M params")  # Log model size

    fft_loss = FFTAmplitudeLoss() if args.lambda_f > 0 else None  # Initialize FFT loss if weight > 0
    det_loss = (DetectionFeatureLoss(args.det_weights, args.det_layers, device) if args.lambda_d > 0 else None)  # Initialize YOLO feature loss if weight > 0

    ds = PairCropDataset(train_items, args.crop, args.crops_per_image)  # Create paired random-crop dataset
    imgs_per_batch = max(1, args.batch_size // args.crops_per_image)  # Compute images per DataLoader batch
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda", worker_init_fn=worker_init)  # Base DataLoader options
    if args.workers > 0:  # Enable persistent workers and prefetching when multiprocessing is active
        kw.update(persistent_workers=True, prefetch_factor=2)  # Avoid respawning workers each epoch
    loader = DataLoader(ds, batch_size=imgs_per_batch, shuffle=True, drop_last=True,  # Build shuffled training DataLoader
                        collate_fn=collate_crops, **kw)  # Flatten image crop stacks into batches
    iters_per_epoch = len(loader)  # Count micro-iterations per epoch
    steps_per_epoch = math.ceil(iters_per_epoch / args.accum)  # Count optimizer steps per epoch
    total_steps = args.epochs * steps_per_epoch  # Compute total optimizer steps across all epochs
    print(f"{len(train_items)} train pairs | {iters_per_epoch} micro-iters/epoch "  # Log dataset and batch stats
          f"({imgs_per_batch * args.crops_per_image} crops each) | {steps_per_epoch} optimizer steps/epoch | "  # Log effective steps
          f"effective batch {imgs_per_batch * args.crops_per_image * args.accum}")  # Log effective batch size

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)  # Initialize AdamW optimizer
    floor = args.min_lr / args.lr  # Compute minimum LR multiplier relative to peak LR

    def lr_lambda(step):  # Compute LR multiplier: linear warmup followed by cosine decay
        if step < args.warmup_steps:  # Linearly ramp LR during warmup phase
            return (step + 1) / args.warmup_steps  # Return fractional warmup multiplier
        prog = min((step - args.warmup_steps) / max(1, total_steps - args.warmup_steps), 1.0)  # Normalized post-warmup progress
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))  # Cosine annealing down to floor

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)  # Attach LR schedule to optimizer
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16  # Select AMP floating-point type
    use_amp = args.amp and device.type == "cuda"  # Enable AMP only when requested and running on CUDA
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)  # Enable GradScaler for fp16

    start_epoch, best_psnr = 0, -1.0  # Initialize starting epoch and best validation PSNR tracker
    last_path = run_dir / "last.pt"  # Path to latest checkpoint for resuming
    if args.resume and last_path.exists():  # Restore training state if resuming from existing checkpoint
        ck = torch.load(last_path, map_location="cpu", weights_only=True)  # Safely load checkpoint onto CPU
        model.load_state_dict(ck["model"])  # Restore model weights
        opt.load_state_dict(ck["opt"])  # Restore optimizer state
        sched.load_state_dict(ck["sched"])  # Restore LR scheduler state
        scaler.load_state_dict(ck["scaler"])  # Restore GradScaler state
        start_epoch, best_psnr = ck["epoch"] + 1, ck["best_psnr"]  # Resume at next epoch with best PSNR preserved
        print(f"resumed from epoch {start_epoch} (best val PSNR {best_psnr:.3f})")  # Report resume state

    log_path = run_dir / "log.csv"  # Path to CSV training log
    if not (args.resume and log_path.exists()):  # Write CSV header for new runs
        with open(log_path, "w", newline="") as f:  # Open log file for writing
            csv.writer(f).writerow(["epoch", "loss", "l1", "fft", "det", "val_psnr", "lr", "minutes"])  # Write column names
    save_json({**vars(args), "cfg": cfg, "params_m": n_params / 1e6}, run_dir / "config.json")  # Save run hyperparameters

    t_start, it_global, stop = time.time(), 0, False  # Initialize wall-clock timer, iteration counter, and stop flag
    timing_t0 = None  # Timestamp recorded after warmup iterations for throughput estimation
    for epoch in range(start_epoch, args.epochs):  # Iterate over training epochs
        model.train()  # Set model to training mode
        sums = torch.zeros(4, device=device)  # Accumulate [total, l1, fft, det] losses over the epoch
        n_it, micro = 0, 0  # Reset epoch iteration counter and gradient accumulation counter
        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False)  # Create epoch progress bar
        for blur, sharp in pbar:  # Loop over micro-batches of paired crops
            blur = blur.to(device, non_blocking=True).float().div_(255)  # Move blurred crops to device and scale to [0,1]
            sharp = sharp.to(device, non_blocking=True).float().div_(255)  # Move sharp crops to device and scale to [0,1]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):  # Forward pass under AMP
                out = model(blur)  # Predict restored image batch
            l1 = F.l1_loss(out.float(), sharp)  # Compute pixel-wise L1 reconstruction loss in fp32
            loss = l1  # Initialize total loss with L1 term
            lf = ld = torch.zeros((), device=device)  # Initialize optional auxiliary losses to zero
            if fft_loss is not None:  # Add frequency-domain amplitude loss when enabled
                lf = fft_loss(out, sharp)  # Compute FFT amplitude L1 loss
                loss = loss + args.lambda_f * lf  # Add weighted FFT loss to total
            if det_loss is not None:  # Add detection-feature perceptual loss when enabled
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):  # Run frozen detector under AMP
                    ld = det_loss(out, sharp)  # Compute normalized YOLO feature L1 distance
                loss = loss + args.lambda_d * ld  # Add weighted detection loss to total
            scaler.scale(loss / args.accum).backward()  # Scale loss by accumulation factor and backpropagate
            micro += 1  # Increment micro-batch accumulation counter
            it_global += 1  # Increment global micro-iteration counter
            n_it += 1  # Increment epoch micro-iteration counter
            sums += torch.stack([loss.detach(), l1.detach(), lf.detach(), ld.detach()]).float()  # Accumulate detached losses

            if micro % args.accum == 0 or n_it == iters_per_epoch:  # Step optimizer at accumulation boundary or epoch end
                scaler.unscale_(opt)  # Unscale gradients before clipping
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # Clip gradient norm
                if scaler.is_enabled():  # When fp16 GradScaler is active
                    scaler.step(opt)  # Conditionally step optimizer if gradients are finite
                    scaler.update()  # Update loss scale factor
                elif torch.isfinite(gn):  # Without GradScaler, guard against NaN/Inf gradients
                    opt.step()  # Apply optimizer parameter update
                opt.zero_grad(set_to_none=True)  # Clear gradients efficiently
                sched.step()  # Advance learning rate scheduler
            if n_it % 25 == 0:  # Update progress bar postfix every 25 micro-iterations
                s = (sums / n_it).tolist()  # Compute running mean losses
                pbar.set_postfix(loss=f"{s[0]:.4f}", l1=f"{s[1]:.4f}")  # Display running total and L1 loss
            if it_global == 20:  # Start steady-state timing after 20 warmup iterations
                if device.type == "cuda":  # Synchronize GPU before recording timestamp
                    torch.cuda.synchronize()  # Wait for queued CUDA kernels to finish
                timing_t0 = time.time()  # Record steady-state timing baseline
            if args.max_iters and it_global >= args.max_iters:  # Check if early iteration cap is reached
                stop = True  # Set stop flag to exit training loop
                break  # Break out of micro-batch loop
        mean = (sums / max(n_it, 1)).tolist()  # Compute epoch average losses

        val_psnr = float("nan")  # Default validation PSNR to NaN if validation is skipped
        if not args.pilot and ((epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs):  # Run validation when due
            model.eval()  # Switch model to evaluation mode
            val_psnr = mean_val_psnr(model, val_items, device, args.val_tile, 32, use_amp, amp_dtype)  # Evaluate tiled val PSNR
            model.train()  # Restore model to training mode
        minutes = (time.time() - t_start) / 60  # Compute elapsed training minutes
        lr_now = opt.param_groups[0]["lr"]  # Read current learning rate
        print(f"epoch {epoch + 1:3d}/{args.epochs} loss {mean[0]:.4f} (l1 {mean[1]:.4f} fft {mean[2]:.4f} "  # Print epoch summary
              f"det {mean[3]:.4f}) val PSNR {val_psnr:.3f} lr {lr_now:.2e} [{minutes:.1f} min]")  # Print val PSNR, LR, and time
        if args.pilot:  # Skip logging and checkpointing during pilot timing runs
            if stop:  # Exit epoch loop once pilot iteration target is reached
                break  # Break out of epoch loop
            continue  # Proceed to next epoch if max_iters not yet reached
        with open(log_path, "a", newline="") as f:  # Append epoch metrics row to log.csv
            csv.writer(f).writerow([epoch + 1, *[round(m, 5) for m in mean], round(val_psnr, 4), lr_now, round(minutes, 2)])  # Write CSV row

        ck = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_psnr": val_psnr,  # Bundle full resume state
              "best_psnr": max(best_psnr, val_psnr if val_psnr == val_psnr else -1),  # Update best PSNR ignoring NaN
              "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}  # Include opt/sched/scaler states
        atomic_torch_save(ck, last_path)  # Atomically write latest checkpoint to last.pt
        if val_psnr == val_psnr and val_psnr > best_psnr:  # Check if val_psnr is non-NaN and beats best_psnr
            best_psnr = val_psnr  # Update best validation PSNR
            atomic_torch_save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val_psnr": val_psnr},  # Save lightweight inference checkpoint
                              run_dir / "best.pt")  # Write to best.pt
            print(f"           ** new best (val PSNR {best_psnr:.3f}) -> best.pt")  # Log new best checkpoint
        if stop:  # Exit epoch loop if max_iters stop flag was triggered
            break  # Break out of epoch loop

    if args.pilot or (stop and args.max_iters):  # Print speed and epoch budget estimate when capped early
        if timing_t0 is not None and it_global > 20:  # Ensure steady-state timing window was measured
            spi = (time.time() - timing_t0) / (it_global - 20)  # Compute seconds per micro-iteration
            per_epoch = spi * iters_per_epoch / 60  # Estimate training minutes per epoch
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0  # Measure peak VRAM in GiB
            print(f"\n[pilot] {spi:.3f} s/iter | ~{per_epoch:.1f} min/epoch (training only) | peak VRAM {peak:.2f} GiB")  # Report speed and VRAM
            print(f"[pilot] for a {args.time_budget_min:.0f}-minute run use about --epochs "  # Recommend epoch count for time budget
                  f"{max(1, int(args.time_budget_min / (per_epoch * 1.1)))}")  # Account for ~10% validation overhead
        if args.pilot:  # Exit without writing DONE marker for pilot runs
            return  # Return early from pilot run
    save_json({**vars(args), "cfg": cfg, "params_m": n_params / 1e6, "best_val_psnr": best_psnr,  # Update config.json with final stats
               "train_minutes": (time.time() - t_start) / 60,  # Record total training time in minutes
               "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if device.type == "cuda" else 0},  # Record peak VRAM
              run_dir / "config.json")  # Write final run metadata JSON
    (run_dir / "DONE").write_text("ok")  # Create DONE sentinel file marking completed training
    print(f"finished. best val PSNR {best_psnr:.3f} dB -> {run_dir / 'best.pt'}")  # Print completion summary
