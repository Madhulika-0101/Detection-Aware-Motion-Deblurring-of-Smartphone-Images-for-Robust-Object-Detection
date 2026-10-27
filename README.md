# DeblurDet - Detection-Aware Motion Deblurring of Smartphone Images

Computer Vision end-semester project (S Madhulika, BL.AI.U4AID24061).
A compact NAFNet-style deblurring network trained on **SloMoBlur** with L1 + FFT-amplitude + a
**detection-aware feature loss** from a frozen YOLOv8n, evaluated by how much it helps a held-out
detector (YOLOv8s) on motion-blurred smartphone photos. Everything runs on a 4 GB RTX 3050 laptop GPU.

```
blurred --> [NAFNet-16, FP16] --> restored --> YOLOv8s (evaluation only)
training loss = L1 + 0.1 * FFT-amplitude L1 + lambda_d * || YOLOv8n-features(restored) - YOLOv8n-features(sharp) ||_1
pseudo ground truth = YOLOv8m (conf >= 0.5) on the SHARP test image
```

---------------------------------------------------------------------------------------------------

## 1. What is different from the written plan (read this once)

| Plan | This implementation | Why |
|---|---|---|
| ~6000 / 600 / 1000 pairs | **~1430 / 160 / 450 pairs** (scene-disjoint) | Your download `40000_42045` holds **2046 pairs**. Splits are 70 / 8 / 22 %. To get closer to the plan, download more folders of `masterda/SloMoBlur` and pass several paths to `--raw-dir`. |
| "split by scene" | Scenes are **inferred**: consecutive file ids are grouped until the 32x32 thumbnail changes by more than `--scene-thr` (0.15). Whole scenes go to one split. | The dataset has no scene/video id. The script prints scene statistics and asserts no scene is shared between splits. Check `data/prepare_summary.json` and tune `--scene-thr` if needed. |
| Detection loss on "backbone features" | YOLOv8n layers **4, 6, 9** (backbone outputs at strides 8/16/32); each layer's L1 is divided by the mean \|target feature\| | Makes `lambda_d` in {0.01, 0.05, 0.1} scale-free. `--det-layers 15 18 21` uses the neck features instead. |
| Checkpoint "by val PSNR and detection score" | `best.pt` = best **val PSNR**. The detection score on val is used to **choose lambda_d** (section 4.5). | Running a detector inside every epoch would cost too much laptop time. |
| mAP | Own COCO-style implementation (`detect.py`, 101-point AP, IoU 0.5:0.95), recall/precision/FP per image at conf >= 0.25, IoU 0.5 | No pycocotools build needed on Windows; unit-checked (perfect = 1.0, empty = 0). |
| Evaluation set | All metrics (PSNR/SSIM/LPIPS and detection) use test images with **>= 1 pseudo-label box**, and the terciles are computed on that set | One consistent set for every table. |
| NAFNet output layer | Zero-initialised, so training starts from "output = input" | Stable start for short laptop runs. |

Licences: the dataset page lists **CC-BY-SA-4.0** (confirm on the dataset card). Ultralytics YOLO is **AGPL-3.0** - fine for coursework, cite it.

---------------------------------------------------------------------------------------------------

## 2. Setup (Windows 11, PowerShell)

```powershell
# 1) install uv (once)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2) in the project folder (the one containing pyproject.toml)
cd path\to\deblurdet
uv sync                                  # downloads Python 3.12, PyTorch +cu130, Ultralytics, ...

# 3) verify GPU, FP16, model forward pass, downloads YOLOv8 n/s/m + LPIPS weights
uv run python -m deblurdet check
```

`pyproject.toml` routes `torch`/`torchvision` on Windows to `https://download.pytorch.org/whl/cu130`
(your CUDA 13.0 build; the 13.1 driver is backward compatible). `uv` installs the newest build on that index;
to match your exact version add `"torch==2.14.1"` to `dependencies` and run `uv sync` again.
`check` must print `torch ... +cu130`, your RTX 3050 and `All good.`

Optional ONNX export: `uv sync --extra onnx`.

> Always run commands as `uv run python -m deblurdet <command>` (the `python -m` form is the safest with
> Windows DataLoader worker processes). `uv run python -m deblurdet --help` lists the commands.

---------------------------------------------------------------------------------------------------

## 3. Data

Expected raw layout (the folder you downloaded):

```
C:\Users\madhu\Downloads\40000_42045\blurred\SloMoBlur_40000.png ...
C:\Users\madhu\Downloads\40000_42045\groundtruth\SloMoBlur_40000.png ...
```
Pairs are matched by the number in the file name. (Your message said "4000 - 42045"; the folder on
Hugging Face is `40000_42045`.) Free disk space needed: roughly 6-8 GB for the resized PNG copies in `data\`.

---------------------------------------------------------------------------------------------------

## 4. Run the whole project

All outputs are written under the current folder: `data\`, `runs\`, `results\`.
Use `--root D:\somewhere` before the command name to write elsewhere.

### 4.1 Prepare data (plan week 2)
```powershell
uv run python -m deblurdet prepare --raw-dir C:\Users\madhu\Downloads\40000_42045
```
Resizes every pair identically (long side <= 1280), stores blur PSNR per pair (the blur-severity measure),
groups scenes, creates scene-disjoint splits, writes `data\manifest.csv`, `data\splits\*.txt` and alignment
overlays in `data\qc\` (**open two or three and check blur/sharp are aligned**).

### 4.2 Pseudo ground truth + spot check
```powershell
uv run python -m deblurdet pseudo-labels --split val
uv run python -m deblurdet pseudo-labels --split test
uv run python -m deblurdet spotcheck --n 50          # makes results\spotcheck\*.jpg + spotcheck.csv
# open the images, fill n_correct / n_wrong / n_missed in the CSV, save, then:
uv run python -m deblurdet spotcheck --summarize     # precision/recall of the pseudo-labels (report this)
```

### 4.3 Baselines without training (plan week 3)
```powershell
uv run python -m deblurdet evaluate --split test --methods sharp blurred unsharp wiener
```
Produces the "sharp (upper reference)", "no restoration" and "classical sharpening" rows.

### 4.4 Pilot, then train (plan weeks 3-5)
**Always run the pilot first.** It trains 200 iterations, prints seconds/iteration and peak VRAM, and
suggests an epoch count for a time budget.
```powershell
uv run python -m deblurdet train --name deblurdet --arch nafnet --lambda-f 0.1 --lambda-d 0.05 --pilot --time-budget-min 60
```
With ~1430 train pairs, 2 crops per image and batch 4, one epoch = ~715 micro-iterations. Then train the core set
(U-Net L1, NAFNet-16 L1, DeblurDet) - same data, crop, optimizer and epochs for all:
```powershell
uv run python -m deblurdet experiments --group core --epochs 30
```
Runs that already finished are skipped, interrupted runs resume from `last.pt`. A single model by hand:
```powershell
uv run python -m deblurdet train --name deblurdet --arch nafnet --width 16 --lambda-f 0.1 --lambda-d 0.05 --epochs 30
```
Defaults: AdamW, lr 2e-4 cosine, 256x256 crops, batch 4 x accumulation 4 (effective 16), FP16 autocast,
gradient clipping 1.0, 2 workers. Keep the laptop plugged in and ventilated; GPU throttling is the main cause of
slow epochs. If you run out of VRAM: `--batch-size 2 --accum 8`.

### 4.5 Choose lambda_d on the validation set (plan week 5)
```powershell
uv run python -m deblurdet experiments --group lambda --epochs 30        # deblurdet (0.05), abl_ld001, abl_ld010
uv run python -m deblurdet evaluate --split val --methods blurred nafnet16_l1 deblurdet abl_ld001 abl_ld010
```
Pick the lambda_d with the best val mAP@0.5 (and look at FP/img). If it is not 0.05, retrain the main model with
`experiments --group core --lambda-d-main 0.1 --suffix _final` and use that run as "DeblurDet".

### 4.6 Ablations and evaluation on test (plan week 6)
```powershell
uv run python -m deblurdet experiments --group ablation --epochs 30      # no-det, no-freq, lambda 0.01/0.1, width 24
uv run python -m deblurdet evaluate --split test                         # every method found in runs\
uv run python -m deblurdet report --split test                           # re-print tables any time
```
Output: `results\test\summary.md` / `summary.csv` - one table for all test images and one each for the heavy /
medium / light blur terciles, with mAP@0.5, mAP@0.5:0.95, recall, precision, FP per image, PSNR, SSIM, LPIPS,
ms/image and "delta mAP50 vs blurred". Second seed (optional):
`experiments --group core --seed 43 --suffix _seed43`, then evaluate again.

### 4.7 Analysis, robustness, demo (plan weeks 7-8)
```powershell
uv run python -m deblurdet figures --kind qualitative                    # blurred | unsharp | NAFNet | DeblurDet | sharp + boxes
uv run python -m deblurdet figures --kind failures --method deblurdet    # worst cases vs blurred
uv run python -m deblurdet figures --kind curves                         # training curves
uv run python -m deblurdet figures --kind severity --methods blurred nafnet16_l1 deblurdet sharp

# robustness: perturb the blurred input (noise / dark / bright), same pseudo-labels
uv run python -m deblurdet evaluate --split test --methods blurred nafnet16_l1 deblurdet --perturb noise
uv run python -m deblurdet evaluate --split test --methods blurred nafnet16_l1 deblurdet --perturb dark

# your own phone photos (not used in training); resized to <= 1280 px like the training data
uv run python -m deblurdet infer --ckpt runs\deblurdet\best.pt --input C:\path\to\photos --output outputs --detect

# latency / VRAM / params table, local demo, optional ONNX
uv run python -m deblurdet benchmark
uv run python -m deblurdet demo --ckpt runs\deblurdet\best.pt            # http://127.0.0.1:7860
uv run python -m deblurdet export-onnx --ckpt runs\deblurdet\best.pt     # needs: uv sync --extra onnx
```
`scripts\run_core.ps1` chains the core steps (edit the path and epochs at the top).

---------------------------------------------------------------------------------------------------

## 5. Project layout

```
pyproject.toml            uv project + cu130 PyTorch index
src/deblurdet/
  cli.py                  command dispatcher
  prepare.py              pairing, resize, scene grouping, scene-disjoint splits, manifest
  pseudo_labels.py        YOLOv8m boxes on sharp images        spotcheck.py   manual pseudo-label check
  dataset.py              random-crop paired dataset            restore.py     full / tiled FP16 inference
  models/nafnet.py        reduced NAFNet (width 16, ~2.0 M params)   models/unet.py   small U-Net baseline
  losses.py               FFT-amplitude loss + frozen-YOLOv8n feature loss
  train.py                AMP + gradient accumulation + cosine LR + resume + pilot
  experiments.py          core / lambda / ablation groups
  classical.py            unsharp mask, Wiener (fixed kernel)
  detect.py               YOLO wrapper + COCO-style mAP, recall, precision, FP/img
  evaluate.py / report.py per-image results -> overall + per-tercile tables
  benchmark.py figures.py infer.py demo.py export_onnx.py check.py
data/     manifest.csv, processed/{blurred,sharp}/, pseudo/{val,test}/, splits/, qc/
runs/<name>/   best.pt, last.pt, log.csv, config.json, DONE
results/       test/summary.{md,csv}, test/<method>.json, figures/, spotcheck/, benchmark.csv
```

## 6. Troubleshooting

* **`torch.cuda.is_available()` is False** - `uv sync` pulled a CPU build. Run `uv pip list | findstr torch`; it must
  end in `+cu130`. Delete `.venv` and `uv sync` again with internet access to download.pytorch.org.
* **CUDA out of memory** - training: `--batch-size 2 --accum 8`, or `--crop 192`. Inference falls back to smaller tiles by itself.
* **Epochs much slower than the pilot** - thermal throttling; plug in, raise the laptop, cap other GPU use (browser video).
  Training can be stopped with Ctrl+C and continued with the same command plus `--resume`.
* **Windows DataLoader errors** - use `--workers 0` (slower) and always the `python -m deblurdet` form.
* **Scenes look wrong** (`prepare` warns about a giant scene, or splits are very unbalanced) - change `--scene-thr`
  (lower = more, smaller scenes) and rerun `prepare`; then rerun `pseudo-labels`.
* **Full-image vs crop mismatch** - the model trains on 256 px crops but is evaluated on 512 px tiles (`--tile`).
  Try `--tile 256` or `0` in `evaluate` and keep whichever you state in the report for *all* methods.
* **Model downloads** - YOLO weights (github.com) and the LPIPS AlexNet weights (download.pytorch.org) are fetched on the
  first `check`; later runs are offline.

## 7. Honest scope notes (put these in the report)

* Blur in SloMoBlur is synthesised by frame averaging; resizing to <= 1280 px shortens the apparent blur (same for all methods).
* Detection numbers are relative to YOLOv8m pseudo-labels, i.e. "how close to detection on the sharp image", not absolute accuracy.
* With ~1430 training pairs and a ~2 M-parameter network, do not expect the PSNR of the published large models; a small or
  negative detection gain is a legitimate finding - report it with the severity breakdown and FP/img.
* Only code, no numbers, is supplied: fill the tables in the plan from `results\test\summary.md` after your runs.
