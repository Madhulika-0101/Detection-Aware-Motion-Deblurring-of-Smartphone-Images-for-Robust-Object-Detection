# Results - split `test`, perturbation `dark`
Evaluation images: 532 (test images with >=1 pseudo-label). Default detector: yolov8s.pt; recall/precision/FP at conf >= 0.25. Blur terciles from PSNR(blurred, sharp): heavy <= 24.55 dB, light > 27.04 dB.

## all (n=532)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.265 | 0.187 | 0.338 | 0.483 | 3.17 | 9.19 | 0.630 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.389 | 0.270 | 0.675 | 0.685 | 2.72 | 9.19 | 0.630 | - | 0.0 | 0.125 |
| NAFNet-16 (L1 only) | 0.268 | 0.188 | 0.340 | 0.478 | 3.26 | 8.98 | 0.623 | - | 248.8 | 0.003 |
| DeblurDet (full) | 0.258 | 0.180 | 0.323 | 0.483 | 3.03 | 9.08 | 0.625 | - | 245.8 | -0.006 |

## heavy blur (lowest PSNR third) (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.327 | 0.231 | 0.316 | 0.420 | 3.97 | 9.14 | 0.591 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.435 | 0.301 | 0.684 | 0.706 | 2.59 | 9.14 | 0.591 | - | 0.0 | 0.107 |
| NAFNet-16 (L1 only) | 0.329 | 0.232 | 0.321 | 0.416 | 4.11 | 8.91 | 0.584 | - | 257.1 | 0.001 |
| DeblurDet (full) | 0.314 | 0.221 | 0.307 | 0.429 | 3.72 | 9.00 | 0.584 | - | 250.2 | -0.013 |

## medium blur (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.304 | 0.215 | 0.356 | 0.546 | 2.61 | 9.10 | 0.632 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.509 | 0.358 | 0.683 | 0.702 | 2.56 | 9.10 | 0.632 | - | 0.0 | 0.205 |
| NAFNet-16 (L1 only) | 0.313 | 0.212 | 0.358 | 0.538 | 2.71 | 8.89 | 0.624 | - | 244.7 | 0.009 |
| DeblurDet (full) | 0.306 | 0.207 | 0.339 | 0.546 | 2.49 | 8.99 | 0.626 | - | 245.8 | 0.001 |

## light blur (highest PSNR third) (n=176)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| No restoration (blurred) | 0.232 | 0.158 | 0.343 | 0.496 | 2.91 | 9.33 | 0.669 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.463 | 0.324 | 0.657 | 0.644 | 3.03 | 9.33 | 0.669 | - | 0.0 | 0.230 |
| NAFNet-16 (L1 only) | 0.235 | 0.162 | 0.342 | 0.491 | 2.95 | 9.14 | 0.662 | - | 244.7 | 0.002 |
| DeblurDet (full) | 0.225 | 0.157 | 0.323 | 0.484 | 2.88 | 9.24 | 0.665 | - | 241.2 | -0.007 |
