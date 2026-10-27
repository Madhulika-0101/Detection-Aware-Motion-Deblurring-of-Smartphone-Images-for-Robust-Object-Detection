# Results - split `test`, perturbation `noise`
Evaluation images: 532 (test images with >=1 pseudo-label). Default detector: yolov8s.pt; recall/precision/FP at conf >= 0.25. Blur terciles from PSNR(blurred, sharp): heavy <= 24.55 dB, light > 27.04 dB.

## all (n=532)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.249 | 0.174 | 0.340 | 0.474 | 3.31 | 24.48 | 0.621 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.364 | 0.247 | 0.665 | 0.674 | 2.82 | 24.48 | 0.621 | - | 0.0 | 0.114 |
| NAFNet-16 (L1 only) | 0.248 | 0.172 | 0.341 | 0.473 | 3.33 | 24.44 | 0.616 | - | 239.8 | -0.001 |
| DeblurDet (full) | 0.250 | 0.173 | 0.345 | 0.475 | 3.34 | 24.44 | 0.614 | - | 223.2 | 0.000 |

## heavy blur (lowest PSNR third) (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.336 | 0.237 | 0.320 | 0.415 | 4.11 | 22.10 | 0.587 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.412 | 0.282 | 0.672 | 0.701 | 2.61 | 22.10 | 0.587 | - | 0.0 | 0.076 |
| NAFNet-16 (L1 only) | 0.331 | 0.234 | 0.321 | 0.412 | 4.17 | 22.09 | 0.583 | - | 249.1 | -0.005 |
| DeblurDet (full) | 0.323 | 0.225 | 0.323 | 0.418 | 4.11 | 22.11 | 0.580 | - | 221.9 | -0.013 |

## medium blur (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.316 | 0.219 | 0.354 | 0.537 | 2.70 | 24.62 | 0.623 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.484 | 0.337 | 0.668 | 0.680 | 2.77 | 24.62 | 0.623 | - | 0.0 | 0.168 |
| NAFNet-16 (L1 only) | 0.316 | 0.220 | 0.354 | 0.534 | 2.73 | 24.59 | 0.619 | - | 236.7 | 0.000 |
| DeblurDet (full) | 0.315 | 0.220 | 0.353 | 0.531 | 2.75 | 24.59 | 0.616 | - | 224.7 | -0.000 |

## light blur (highest PSNR third) (n=176)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.237 | 0.165 | 0.348 | 0.482 | 3.12 | 26.74 | 0.653 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.434 | 0.292 | 0.655 | 0.640 | 3.07 | 26.74 | 0.653 | - | 0.0 | 0.198 |
| NAFNet-16 (L1 only) | 0.236 | 0.165 | 0.348 | 0.486 | 3.07 | 26.68 | 0.648 | - | 233.7 | -0.000 |
| DeblurDet (full) | 0.246 | 0.171 | 0.361 | 0.487 | 3.18 | 26.66 | 0.645 | - | 223.0 | 0.009 |
