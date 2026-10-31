# DeblurDet – Detection-Aware Motion Deblurring of Smartphone Images

Computer Vision end-semester project (S Madhulika, BL.AI.U4AID24061). Everything runs on a laptop with an
NVIDIA RTX 3050 (4 GB VRAM) under Windows 11, using `uv`.

The project asks: **can a small deblurring network, trained on SloMoBlur blur–sharp pairs and run before an
off-the-shelf detector, recover the detection accuracy that motion blur destroys?**

**Short answer (on this data and compute budget): no – but adapting the detector to blurred images does.**
The full write-up (all experiments, the diagnosis and the limitations) is the Word report in `docs/`.

```
blurred --> [NAFNet-16, FP16] --> restored --> YOLOv8s (evaluation only)
training loss = L1 + 0.1 * FFT-amplitude L1 + lambda_d * || YOLOv8n-features(restored) - YOLOv8n-features(sharp) ||_1
pseudo ground truth = YOLOv8m (conf >= 0.5) on the SHARP test image
control experiment  = YOLOv8s fine-tuned directly on BLURRED images with the sharp-frame pseudo-labels
```

---------------------------------------------------------------------------------------------------

## 1. Key results

532 test images (4 scenes), YOLOv8s evaluated against YOLOv8m pseudo-labels from the sharp frames.

| Input / model | mAP@0.5 | Recall | PSNR (dB) |
|---|---|---|---|
| Sharp image (upper reference) | 0.645 | 0.920 | – |
| **Blurred image, no restoration** | **0.257** | **0.352** | 25.97 |
| Unsharp mask / Wiener (fixed kernel) | 0.238 / 0.219 | 0.342 / 0.279 | 24.15 / 21.98 |
| Small U-Net (L1) | 0.248 | 0.356 | 26.03 |
| NAFNet-16 (L1 only) | 0.256 | 0.352 | 26.01 |
| DeblurDet (L1 + FFT + detection loss, lambda_d = 0.05) | 0.256 | 0.356 | 26.03 |
| **YOLOv8s fine-tuned on blurred images** (2 seeds) | **0.383 / 0.384** | **0.702 / 0.701** | – |
| YOLOv8s fine-tuned on *sharp* images (control), blurred test input | 0.182 | 0.278 | – |

* **Blur is costly:** detection falls from 0.645 to 0.257 mAP@0.5 and recall from 0.92 to 0.35.
* **No restoration model helped.** Nine trained variants (U-Net, NAFNet-16/24, loss ablations, lambda_d from 0.01 to 1.0)
  stayed within +0.06 dB of the blurred input; the training L1 loss stayed at the level of the identity map, and the
  detection loss fell only about 2 % even at lambda_d = 1.0.
* **Not a noise or alignment floor** (data diagnostic): static regions agree closely and the pairs are aligned to a fraction of a
  pixel. The best-supported explanation is temporal ambiguity: the sharp reference is one instant of a long averaged
  window and contains objects that are barely visible in the blurred frame. Under-training (about 5,000 updates) and the
  small number of scenes (24) are **not** excluded.
* **Detector adaptation works:** fine-tuning YOLOv8s on blurred images doubles recall, reproducibly across two seeds, all blur
  terciles and all nine test blocks; fine-tuning on sharp images does not. The gain also holds under added noise
  (+0.114 mAP@0.5) and darkening (+0.125), versus +0.126 unperturbed.
* **Practical:** training uses 1.1–1.7 GiB of VRAM; NAFNet-16 restores a 1,280×720 image in about 115 ms (about 220 ms tiled).

Caveats to keep in mind: only 4 test scenes, pseudo-labels instead of human labels, one seed per restoration model,
the fine-tuned detector is a specialist (0.351 mAP on sharp images, forgets rare classes such as *backpack*), and no
independent real-photo test was done. See Section 9 and the report.

---------------------------------------------------------------------------------------------------

## 2. Repository layout

```
pyproject.toml, uv.lock       uv project; PyTorch cu130 wheels on Windows
.python-version               3.12
scripts/run_core.ps1          chained core pipeline (edit the path and epochs)
src/deblurdet/
  cli.py                      command dispatcher:  uv run python -m deblurdet <command>
  prepare.py                  pairing, resize, blur PSNR, scene grouping, scene-disjoint splits, QC overlays
  pseudo_labels.py            YOLOv8m reference boxes on sharp images
  spotcheck.py                sheet for a manual check of the pseudo-labels
  dataset.py  restore.py      random-crop dataset;  full / tiled FP16 inference
  models/nafnet.py unet.py    reduced NAFNet (1.99 M params), small U-Net (1.95 M)
  losses.py                   FFT-amplitude loss + frozen-YOLOv8n feature loss
  train.py experiments.py     training loop (AMP, accumulation, resume, pilot);  core / ablation run groups
  classical.py                unsharp mask, Wiener deconvolution
  detect.py                   YOLO wrapper + COCO-style mAP / recall / precision / FP implementation
  evaluate.py report.py       per-image results -> overall and per-blur-tercile tables
  benchmark.py figures.py infer.py demo.py export_onnx.py check.py
  app_launcher.py streamlit_app.py demo_core.py   live Streamlit demo
  pretrained.py               official NAFNet GoPro / REDS weights loader
  diagnose.py                 data diagnostic (why can the L1 loss not go below the identity level?)
  finetune_det.py             detector fine-tuning control experiment
docs/                         report (.docx) and the small result files kept for reference
data/  runs/  results/  weights/   generated or downloaded locally, not committed (see .gitignore)
```

---------------------------------------------------------------------------------------------------

## 3. Requirements and setup

Windows 11 with an NVIDIA GPU (developed on an RTX 3050 Laptop GPU, 4 GB; driver supporting CUDA 13.x).

```powershell
# install uv once
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

cd path\to\deblurdet
uv sync                                    # Python 3.12, PyTorch +cu130, Ultralytics, ...
uv run python -m deblurdet check           # GPU, FP16, model forward passes, downloads YOLOv8 n/s/m + LPIPS weights
```

`pyproject.toml` sends `torch` / `torchvision` on Windows to `https://download.pytorch.org/whl/cu130`.
`check` must print `torch ... +cu130`, your GPU name and `All good.` Optional ONNX tools: `uv sync --extra onnx`.

> Always run commands as `uv run python -m deblurdet <command>` (safest with Windows DataLoader workers).
> `uv run python -m deblurdet --help` lists all commands; `<command> --help` lists its options.

---------------------------------------------------------------------------------------------------

## 4. Data

Download the folder `40000_42045` of `masterda/SloMoBlur` from Hugging Face. Expected layout:

```
C:\Users\madhu\Downloads\40000_42045\blurred\SloMoBlur_40000.png ...
C:\Users\madhu\Downloads\40000_42045\groundtruth\SloMoBlur_40000.png ...
```

Pairs are matched by the number in the file name. This subset has **2,046 pairs**, which `prepare` turns into
1,332 train / 182 validation / 532 test pairs (24 automatically inferred scenes; whole scenes go to one split).
Allow about 6–8 GB of free disk space for the resized copies in `data/`.
**The data is not part of this repository.** The dataset page lists a CC-BY-SA-4.0 licence (confirm on the dataset card).

---------------------------------------------------------------------------------------------------

## 5. Reproducing the experiments

Outputs go to `data/`, `runs/` and `results/` under the current folder (`--root DIR` before the command name changes this).
Times are those measured on the RTX 3050 laptop.

### 5.1 Data and baselines
```powershell
uv run python -m deblurdet prepare --raw-dir C:\Users\madhu\Downloads\40000_42045
uv run python -m deblurdet pseudo-labels --split val
uv run python -m deblurdet pseudo-labels --split test
uv run python -m deblurdet evaluate --split test --methods sharp blurred unsharp wiener
```
Check `data\qc\*.jpg` (alignment overlays) and `data\prepare_summary.json`. Change `--scene-thr` if the scene counts look wrong.

### 5.2 Restoration models (30 epochs each)
```powershell
uv run python -m deblurdet train --name deblurdet --arch nafnet --lambda-f 0.1 --lambda-d 0.05 --pilot   # timing run first
uv run python -m deblurdet experiments --group core --epochs 30        # unet_l1 (32 min), nafnet16_l1 (49 min), deblurdet (65 min)
uv run python -m deblurdet experiments --group ablation --epochs 30    # no-det, no-FFT, lambda_d 0.01 / 0.1, width 24 (about 68 min)
uv run python -m deblurdet train --name ld050 --arch nafnet --lambda-f 0.1 --lambda-d 0.5 --epochs 30    # 70 min
uv run python -m deblurdet train --name ld100 --arch nafnet --lambda-f 0.1 --lambda-d 1.0 --epochs 30    # 80 min
uv run python -m deblurdet evaluate --split test                        # every method found in runs\ -> results\test\summary.md
uv run python -m deblurdet evaluate --split val --methods blurred nafnet16_l1 deblurdet abl_ld010 ld050 ld100 --no-lpips
uv run python -m deblurdet benchmark
```
Finished runs are skipped; interrupted runs resume from `last.pt`. Keep the laptop plugged in and ventilated; use
`--batch-size 2 --accum 8` if you run out of VRAM.

### 5.3 Diagnostics
```powershell
uv run python -m deblurdet train --name probe --arch nafnet --lr 1e-3 --accum 1 --warmup-steps 200 --epochs 5 --val-n 24
uv run python -m deblurdet diagnose --split train --n 60        # results\diagnose\diagnose.json + pairs.png
uv run python -m deblurdet figures --kind qualitative
uv run python -m deblurdet figures --kind failures --method ld100
uv run python -m deblurdet figures --kind curves
```

### 5.4 Detector-adaptation control experiment
```powershell
uv run python -m deblurdet pseudo-labels --split train
uv run python -m deblurdet finetune-det --epochs 25 --batch 8                       # about 16 min
uv run python -m deblurdet evaluate --split test --methods blurred sharp --det-weights runs\yolo_ft\ft_blurred\weights\best.pt --tag ft_blurred --no-lpips
uv run python -m deblurdet finetune-det --source sharp --epochs 25 --batch 8        # control: sharp training images
uv run python -m deblurdet evaluate --split test --methods blurred sharp --det-weights runs\yolo_ft\ft_sharp\weights\best.pt --tag ft_sharp --no-lpips
uv run python -m deblurdet finetune-det --seed 1 --name ft_blurred_s1 --epochs 25 --batch 8   # second seed
uv run python -m deblurdet evaluate --split test --methods blurred sharp --det-weights runs\yolo_ft\ft_blurred_s1\weights\best.pt --tag ft_blurred_s1 --no-lpips
```
Rows tagged `[detector fine-tuned: ...]` appear next to the off-the-shelf rows in `results\test\summary.md`.

### 5.5 Robustness (perturbation applied to the blurred input only)
```powershell
uv run python -m deblurdet evaluate --split test --methods blurred nafnet16_l1 deblurdet --perturb noise --no-lpips
uv run python -m deblurdet evaluate --split test --methods blurred nafnet16_l1 deblurdet --perturb dark --no-lpips
uv run python -m deblurdet evaluate --split test --methods blurred --det-weights runs\yolo_ft\ft_blurred\weights\best.pt --tag ft_blurred --perturb noise --no-lpips
uv run python -m deblurdet evaluate --split test --methods blurred --det-weights runs\yolo_ft\ft_blurred\weights\best.pt --tag ft_blurred --perturb dark --no-lpips
```
Defaults: Gaussian noise sigma = 0.03 (0–1 scale), darkening x 0.5; results in `results\test__noise\` and `results\test__dark\`.

### 5.6 Implemented but not used for the reported results
```powershell
uv run python -m deblurdet spotcheck --n 50                    # fill n_correct / n_wrong / n_missed, then add --summarize
uv run python -m deblurdet infer --ckpt runs\deblurdet\best.pt --input my_photos --output outputs --detect
uv run python -m deblurdet demo --ckpt runs\deblurdet\best.pt  # local Gradio demo, http://127.0.0.1:7860
uv run python -m deblurdet export-onnx --ckpt runs\deblurdet\best.pt   # needs: uv sync --extra onnx
```

### 5.7 Live demo (Streamlit) and pretrained NAFNet weights

```powershell
uv sync                                            # installs streamlit as well
uv run python -m deblurdet app                     # opens http://localhost:8501
```
The dashboard shows, for one image, a grid of **restoration variants (columns) x detectors (rows)**; every panel has the boxes with
*class + confidence*, object count, mean confidence and a detections table. Modes: **Your image** (upload or camera),
**Test-set browser** (sharp frame + reference boxes, "found k of N" per panel, filter by blur severity), **Blur playground**
(synthetic motion blur with PSNR/SSIM against the sharp photo), **Batch** (many photos -> table + CSV), **About & results**.
Extras: a blur meter that recommends a detector, change heat-maps (how much each model altered the image), magenta
highlights for objects only the fine-tuned detector finds, a confidence slider that filters instantly, and zip/CSV downloads.

Optional pretrained deblurring models (official NAFNet, MIT licence; download from the "Pretrained models" table of the NAFNet
GitHub README and keep the file names):

```
weights\NAFNet-GoPro-width32.pth      weights\NAFNet-GoPro-width64.pth      weights\NAFNet-REDS-width64.pth
```
```powershell
uv run python -m deblurdet pretrained-check        # expect: gopro_w32 17.1 M params, gopro_w64 67.9 M params
uv run python -m deblurdet evaluate --split test --methods gopro_w32 gopro_w64 --no-lpips     # zero-shot rows in the test table
uv run python -m deblurdet benchmark --methods gopro_w32 gopro_w64
```
Method names `gopro_w32`, `gopro_w64` and `reds_w64` also work in `evaluate`, `benchmark` and the demo. These models were trained on
GoPro / REDS blur, not SloMoBlur, so their results here are zero-shot.

---------------------------------------------------------------------------------------------------

## 6. Method summary

* **Restoration model:** NAFNet-style U-Net, width 16, encoder blocks [1, 1, 2, 4], 2 middle blocks, residual output, output layer
  zero-initialised (training starts at the identity map). 1.99 M parameters. Baseline: small CNN U-Net, 1.95 M.
* **Losses:** `L = L1 + lambda_f * L_FFT + lambda_d * L_det`; `L_det` compares frozen YOLOv8n features (layers 4, 6, 9 =
  strides 8/16/32) of the restored and sharp crop, each layer divided by the mean target-feature magnitude.
* **Training:** AdamW, lr 2e-4 cosine to 1e-6, 256x256 crops, batch 4 x accumulation 4, FP16 autocast, 30 epochs
  (about 5,000 updates), checkpoint chosen by validation PSNR.
* **Inference:** 512 px tiles, 32 px overlap, linear-ramp blending, FP16.
* **Evaluation:** YOLOv8s (different from the YOLOv8n in the loss and the YOLOv8m labeller), own COCO-style AP implementation;
  recall / precision / FP per image at confidence >= 0.25, IoU 0.5; results overall and per blur tercile (terciles of
  PSNR between blurred and sharp image).
* **Detector fine-tuning:** YOLOv8s, AdamW lr 3e-4, <= 25 epochs, batch 8, image size 640, default Ultralytics augmentation,
  trained on blurred (or sharp) training images with the sharp-frame pseudo-labels.

---------------------------------------------------------------------------------------------------

## 7. Output files

| Path | Content |
|---|---|
| `data/manifest.csv`, `data/prepare_summary.json` | splits, blur PSNR per pair, scene ids |
| `data/pseudo/<split>/labels/*.txt`, `index.json` | pseudo ground-truth boxes (YOLO format) |
| `runs/<name>/best.pt`, `last.pt`, `log.csv`, `config.json`, `DONE` | one folder per trained restoration model |
| `runs/yolo_ft/<name>/weights/best.pt` | fine-tuned detectors (Ultralytics output) |
| `results/test/summary.md`, `summary.csv`, `<method>.json` | tables and per-image metrics / detections |
| `results/test__noise`, `results/test__dark` | robustness tables |
| `results/benchmark.csv`, `results/diagnose/`, `results/figures/` | latency / VRAM, data diagnostic, figures |

---------------------------------------------------------------------------------------------------

## 8. Troubleshooting

* **`torch.cuda.is_available()` is False** – `uv sync` pulled a CPU build. `uv pip list | findstr torch` must show `+cu130`; delete `.venv` and run `uv sync` again with internet access.
* **CUDA out of memory** – `--batch-size 2 --accum 8` (training) or `--batch 4` (detector fine-tuning). Inference halves its tile size by itself.
* **Epochs slower than the pilot** – GPU thermal throttling; stop with Ctrl+C and continue with `--resume`.
* **Windows DataLoader errors** – use `--workers 0` and always the `python -m deblurdet` form.
* **Scene splits look unbalanced** – adjust `--scene-thr` (lower = more, smaller scenes), then rerun `prepare` and `pseudo-labels`.
* **First run downloads weights** – YOLOv8 (GitHub) and LPIPS AlexNet (download.pytorch.org); later runs work offline.

---------------------------------------------------------------------------------------------------

## 9. Limitations (read before citing the numbers)

* 24 inferred scenes; validation and test have 4 scenes each, so images are strongly correlated and differences of about 0.02 mAP@0.5 are noise.
* Reference boxes are YOLOv8m detections on the sharp frame, not human labels; the manual spot check was **not** carried out.
* One seed per restoration model (two for detector fine-tuning); about 5,000 updates per model, far fewer than published NAFNet recipes.
* Images were downscaled to <= 1,280 px. No independently captured photographs were evaluated.
* The robustness test used one noise level, one noise draw per image and one darkening factor.
* Precision and FP/img are inflated in absolute terms (reference confidence 0.5 vs evaluation 0.25); use them to compare methods.

---------------------------------------------------------------------------------------------------

## 10. Licences and acknowledgements

* Dataset: SloMoBlur (`masterda/SloMoBlur`), listed as CC-BY-SA-4.0 – not redistributed here.
* Detectors: Ultralytics YOLOv8 (AGPL-3.0). If you add a licence to this repository, AGPL-3.0 is the safe choice.
* Methods and tools: NAFNet (Chen et al., ECCV 2022), LPIPS (Zhang et al., CVPR 2018), PyTorch, scikit-image, OpenCV, uv.
* Full reference list: see the report in `docs/`.
