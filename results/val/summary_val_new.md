# Results - split `val`, perturbation `none`
Evaluation images: 181 (test images with >=1 pseudo-label). Default detector: runs\yolo_ft\ft_blurred\weights\best.pt; recall/precision/FP at conf >= 0.25. Blur terciles from PSNR(blurred, sharp): heavy <= 23.86 dB, light > 26.33 dB.

## all (n=181)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.501 | 0.370 | 0.767 | 0.674 | 2.94 | - | - | - | 0.0 | 0.270 |
| No restoration (blurred) | 0.231 | 0.149 | 0.245 | 0.318 | 4.18 | 25.29 | 0.853 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.580 | 0.399 | 0.728 | 0.702 | 2.45 | 25.29 | 0.853 | - | 0.0 | 0.349 |
| NAFNet-16 (L1 only) | 0.230 | 0.148 | 0.247 | 0.314 | 4.29 | 25.33 | 0.854 | - | 234.2 | -0.001 |
| DeblurDet (full) | 0.225 | 0.151 | 0.243 | 0.313 | 4.23 | 25.38 | 0.853 | - | 223.0 | -0.006 |
| - lambda_d = 0.1 | 0.227 | 0.153 | 0.249 | 0.331 | 3.98 | 25.36 | 0.852 | - | 238.6 | -0.004 |
| ld050 | 0.231 | 0.149 | 0.248 | 0.314 | 4.29 | 25.32 | 0.853 | - | 251.8 | -0.000 |
| ld100 | 0.231 | 0.148 | 0.247 | 0.314 | 4.28 | 25.31 | 0.852 | - | 242.7 | -0.001 |

## heavy blur (lowest PSNR third) (n=61)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.617 | 0.465 | 0.701 | 0.644 | 2.80 | - | - | - | 0.0 | 0.354 |
| No restoration (blurred) | 0.262 | 0.147 | 0.258 | 0.335 | 3.70 | 22.08 | 0.788 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.648 | 0.444 | 0.645 | 0.643 | 2.59 | 22.08 | 0.788 | - | 0.0 | 0.386 |
| NAFNet-16 (L1 only) | 0.262 | 0.146 | 0.258 | 0.328 | 3.84 | 22.11 | 0.789 | - | 221.8 | -0.000 |
| DeblurDet (full) | 0.255 | 0.148 | 0.258 | 0.323 | 3.92 | 22.18 | 0.786 | - | 221.2 | -0.007 |
| - lambda_d = 0.1 | 0.251 | 0.146 | 0.258 | 0.333 | 3.74 | 22.16 | 0.786 | - | 243.4 | -0.011 |
| ld050 | 0.264 | 0.150 | 0.260 | 0.330 | 3.82 | 22.10 | 0.788 | - | 255.1 | 0.002 |
| ld100 | 0.262 | 0.145 | 0.260 | 0.329 | 3.85 | 22.09 | 0.787 | - | 241.8 | -0.000 |

## medium blur (n=60)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.519 | 0.399 | 0.769 | 0.659 | 3.33 | - | - | - | 0.0 | 0.326 |
| No restoration (blurred) | 0.193 | 0.147 | 0.241 | 0.282 | 5.13 | 25.09 | 0.848 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.622 | 0.451 | 0.738 | 0.696 | 2.70 | 25.09 | 0.848 | - | 0.0 | 0.429 |
| NAFNet-16 (L1 only) | 0.192 | 0.146 | 0.247 | 0.281 | 5.28 | 25.13 | 0.850 | - | 262.2 | -0.001 |
| DeblurDet (full) | 0.193 | 0.149 | 0.237 | 0.280 | 5.10 | 25.18 | 0.848 | - | 221.8 | 0.000 |
| - lambda_d = 0.1 | 0.200 | 0.151 | 0.241 | 0.293 | 4.87 | 25.15 | 0.847 | - | 239.1 | 0.007 |
| ld050 | 0.193 | 0.147 | 0.245 | 0.281 | 5.23 | 25.12 | 0.848 | - | 244.5 | 0.000 |
| ld100 | 0.193 | 0.147 | 0.243 | 0.280 | 5.22 | 25.11 | 0.848 | - | 242.3 | 0.000 |

## light blur (highest PSNR third) (n=60)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.516 | 0.394 | 0.822 | 0.713 | 2.70 | - | - | - | 0.0 | 0.252 |
| No restoration (blurred) | 0.264 | 0.209 | 0.239 | 0.345 | 3.70 | 28.76 | 0.924 | - | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.626 | 0.445 | 0.794 | 0.760 | 2.05 | 28.76 | 0.924 | - | 0.0 | 0.362 |
| NAFNet-16 (L1 only) | 0.262 | 0.208 | 0.239 | 0.341 | 3.77 | 28.82 | 0.926 | - | 218.8 | -0.002 |
| DeblurDet (full) | 0.266 | 0.211 | 0.237 | 0.345 | 3.67 | 28.84 | 0.925 | - | 225.8 | 0.002 |
| - lambda_d = 0.1 | 0.277 | 0.218 | 0.249 | 0.379 | 3.33 | 28.82 | 0.925 | - | 233.3 | 0.013 |
| ld050 | 0.265 | 0.210 | 0.241 | 0.340 | 3.82 | 28.80 | 0.925 | - | 255.7 | 0.001 |
| ld100 | 0.263 | 0.208 | 0.241 | 0.342 | 3.78 | 28.79 | 0.924 | - | 244.0 | -0.002 |
