# Results - split `test`, perturbation `none`
Evaluation images: 532 (test images with >=1 pseudo-label). Default detector: yolov8s.pt; recall/precision/FP at conf >= 0.25. Blur terciles from PSNR(blurred, sharp): heavy <= 24.55 dB, light > 27.04 dB.

## all (n=532)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) | 0.645 | 0.553 | 0.920 | 0.566 | 6.17 | - | - | - | 0.0 | 0.388 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.351 | 0.257 | 0.661 | 0.666 | 2.91 | - | - | - | 0.0 | 0.095 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred_s1] | 0.351 | 0.256 | 0.651 | 0.667 | 2.85 | - | - | - | 0.0 | 0.095 |
| Sharp image (upper reference) [detector fine-tuned: ft_sharp] | 0.469 | 0.361 | 0.838 | 0.666 | 3.68 | - | - | - | 0.0 | 0.213 |
| No restoration (blurred) | 0.257 | 0.178 | 0.352 | 0.456 | 3.67 | 25.97 | 0.866 | 0.192 | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.383 | 0.267 | 0.702 | 0.676 | 2.94 | 25.97 | 0.866 | - | 0.0 | 0.126 |
| No restoration (blurred) [detector fine-tuned: ft_blurred_s1] | 0.384 | 0.267 | 0.701 | 0.672 | 3.00 | 25.97 | 0.866 | - | 0.0 | 0.128 |
| No restoration (blurred) [detector fine-tuned: ft_sharp] | 0.182 | 0.114 | 0.278 | 0.571 | 1.83 | 25.97 | 0.866 | - | 0.0 | -0.075 |
| Classical: unsharp mask | 0.238 | 0.162 | 0.342 | 0.448 | 3.69 | 24.15 | 0.796 | 0.231 | 9.2 | -0.019 |
| Classical: Wiener (fixed kernel) | 0.219 | 0.141 | 0.279 | 0.499 | 2.45 | 21.98 | 0.611 | 0.419 | 287.7 | -0.038 |
| Small U-Net (L1) | 0.248 | 0.171 | 0.356 | 0.457 | 3.71 | 26.03 | 0.868 | 0.186 | 118.6 | -0.008 |
| NAFNet-16 (L1 only) | 0.256 | 0.178 | 0.352 | 0.455 | 3.70 | 26.01 | 0.867 | 0.188 | 229.5 | -0.001 |
| DeblurDet (full) | 0.256 | 0.179 | 0.356 | 0.459 | 3.68 | 26.03 | 0.865 | 0.184 | 233.3 | -0.001 |
| - without detection loss | 0.255 | 0.178 | 0.353 | 0.455 | 3.70 | 26.01 | 0.867 | 0.188 | 233.0 | -0.001 |
| - without frequency loss | 0.264 | 0.184 | 0.359 | 0.459 | 3.71 | 26.04 | 0.865 | 0.185 | 227.4 | 0.007 |
| - lambda_d = 0.01 | 0.256 | 0.178 | 0.352 | 0.454 | 3.70 | 26.01 | 0.867 | 0.187 | 239.3 | -0.001 |
| - lambda_d = 0.1 | 0.274 | 0.191 | 0.362 | 0.462 | 3.69 | 26.00 | 0.864 | 0.185 | 232.8 | 0.018 |
| - width 24 | 0.255 | 0.178 | 0.360 | 0.457 | 3.74 | 26.04 | 0.866 | 0.183 | 310.7 | -0.002 |
| ld050 | 0.252 | 0.173 | 0.358 | 0.459 | 3.70 | 26.00 | 0.865 | 0.187 | 228.7 | -0.004 |
| ld100 | 0.256 | 0.177 | 0.353 | 0.455 | 3.70 | 25.99 | 0.865 | 0.188 | 227.4 | -0.001 |

## heavy blur (lowest PSNR third) (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) | 0.785 | 0.677 | 0.919 | 0.555 | 6.71 | - | - | - | 0.0 | 0.471 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.389 | 0.288 | 0.670 | 0.687 | 2.78 | - | - | - | 0.0 | 0.075 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred_s1] | 0.383 | 0.278 | 0.645 | 0.668 | 2.92 | - | - | - | 0.0 | 0.069 |
| Sharp image (upper reference) [detector fine-tuned: ft_sharp] | 0.534 | 0.412 | 0.846 | 0.684 | 3.56 | - | - | - | 0.0 | 0.220 |
| No restoration (blurred) | 0.314 | 0.218 | 0.326 | 0.393 | 4.58 | 22.80 | 0.809 | 0.264 | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.427 | 0.297 | 0.703 | 0.697 | 2.78 | 22.80 | 0.809 | - | 0.0 | 0.113 |
| No restoration (blurred) [detector fine-tuned: ft_blurred_s1] | 0.432 | 0.297 | 0.701 | 0.693 | 2.83 | 22.80 | 0.809 | - | 0.0 | 0.117 |
| No restoration (blurred) [detector fine-tuned: ft_sharp] | 0.224 | 0.138 | 0.257 | 0.525 | 2.12 | 22.80 | 0.809 | - | 0.0 | -0.090 |
| Classical: unsharp mask | 0.351 | 0.237 | 0.321 | 0.394 | 4.50 | 21.83 | 0.742 | 0.293 | 8.8 | 0.037 |
| Classical: Wiener (fixed kernel) | 0.296 | 0.198 | 0.256 | 0.489 | 2.43 | 20.51 | 0.580 | 0.463 | 355.2 | -0.019 |
| Small U-Net (L1) | 0.304 | 0.210 | 0.329 | 0.395 | 4.58 | 22.84 | 0.811 | 0.258 | 118.7 | -0.010 |
| NAFNet-16 (L1 only) | 0.313 | 0.217 | 0.326 | 0.392 | 4.60 | 22.83 | 0.810 | 0.260 | 228.8 | -0.001 |
| DeblurDet (full) | 0.316 | 0.219 | 0.333 | 0.397 | 4.61 | 22.85 | 0.807 | 0.255 | 241.1 | 0.002 |
| - without detection loss | 0.313 | 0.217 | 0.325 | 0.393 | 4.58 | 22.83 | 0.810 | 0.260 | 230.7 | -0.001 |
| - without frequency loss | 0.318 | 0.222 | 0.334 | 0.397 | 4.62 | 22.85 | 0.807 | 0.256 | 228.3 | 0.003 |
| - lambda_d = 0.01 | 0.313 | 0.218 | 0.326 | 0.391 | 4.63 | 22.83 | 0.810 | 0.260 | 254.7 | -0.001 |
| - lambda_d = 0.1 | 0.327 | 0.229 | 0.338 | 0.403 | 4.56 | 22.83 | 0.806 | 0.257 | 232.1 | 0.012 |
| - width 24 | 0.313 | 0.217 | 0.339 | 0.400 | 4.64 | 22.85 | 0.808 | 0.254 | 317.3 | -0.001 |
| ld050 | 0.307 | 0.211 | 0.331 | 0.396 | 4.60 | 22.82 | 0.808 | 0.259 | 237.0 | -0.007 |
| ld100 | 0.314 | 0.217 | 0.325 | 0.392 | 4.60 | 22.81 | 0.808 | 0.260 | 229.0 | -0.001 |

## medium blur (n=178)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) | 0.716 | 0.601 | 0.931 | 0.580 | 5.96 | - | - | - | 0.0 | 0.399 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.468 | 0.346 | 0.665 | 0.674 | 2.84 | - | - | - | 0.0 | 0.152 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred_s1] | 0.429 | 0.315 | 0.668 | 0.691 | 2.63 | - | - | - | 0.0 | 0.113 |
| Sharp image (upper reference) [detector fine-tuned: ft_sharp] | 0.612 | 0.483 | 0.857 | 0.681 | 3.55 | - | - | - | 0.0 | 0.295 |
| No restoration (blurred) | 0.316 | 0.211 | 0.365 | 0.516 | 3.02 | 25.89 | 0.869 | 0.191 | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.517 | 0.366 | 0.704 | 0.687 | 2.83 | 25.89 | 0.869 | - | 0.0 | 0.200 |
| No restoration (blurred) [detector fine-tuned: ft_blurred_s1] | 0.482 | 0.336 | 0.712 | 0.684 | 2.90 | 25.89 | 0.869 | - | 0.0 | 0.165 |
| No restoration (blurred) [detector fine-tuned: ft_sharp] | 0.233 | 0.146 | 0.293 | 0.670 | 1.28 | 25.89 | 0.869 | - | 0.0 | -0.083 |
| Classical: unsharp mask | 0.281 | 0.201 | 0.361 | 0.532 | 2.80 | 24.38 | 0.805 | 0.223 | 9.4 | -0.035 |
| Classical: Wiener (fixed kernel) | 0.300 | 0.193 | 0.292 | 0.519 | 2.38 | 22.26 | 0.624 | 0.407 | 255.6 | -0.017 |
| Small U-Net (L1) | 0.317 | 0.211 | 0.370 | 0.517 | 3.06 | 25.94 | 0.871 | 0.185 | 118.7 | 0.001 |
| NAFNet-16 (L1 only) | 0.316 | 0.211 | 0.366 | 0.518 | 3.01 | 25.92 | 0.870 | 0.187 | 230.8 | -0.001 |
| DeblurDet (full) | 0.315 | 0.219 | 0.367 | 0.516 | 3.03 | 25.94 | 0.868 | 0.182 | 229.1 | -0.002 |
| - without detection loss | 0.316 | 0.212 | 0.367 | 0.516 | 3.04 | 25.92 | 0.870 | 0.186 | 235.8 | -0.000 |
| - without frequency loss | 0.326 | 0.221 | 0.370 | 0.519 | 3.03 | 25.95 | 0.869 | 0.183 | 226.7 | 0.010 |
| - lambda_d = 0.01 | 0.316 | 0.212 | 0.365 | 0.516 | 3.02 | 25.92 | 0.870 | 0.186 | 233.2 | -0.000 |
| - lambda_d = 0.1 | 0.336 | 0.225 | 0.368 | 0.513 | 3.08 | 25.92 | 0.868 | 0.182 | 231.8 | 0.019 |
| - width 24 | 0.305 | 0.215 | 0.367 | 0.509 | 3.12 | 25.95 | 0.869 | 0.182 | 307.5 | -0.012 |
| ld050 | 0.324 | 0.215 | 0.371 | 0.520 | 3.03 | 25.91 | 0.868 | 0.185 | 225.3 | 0.008 |
| ld100 | 0.315 | 0.210 | 0.367 | 0.519 | 3.01 | 25.90 | 0.868 | 0.187 | 226.9 | -0.001 |

## light blur (highest PSNR third) (n=176)

| Method | mAP@0.5 | mAP@0.5:0.95 | Recall | Precision | FP/img | PSNR | SSIM | LPIPS | ms/img | dmAP50 vs blurred |
|---|---|---|---|---|---|---|---|---|---|---|
| Sharp image (upper reference) | 0.669 | 0.563 | 0.910 | 0.565 | 5.85 | - | - | - | 0.0 | 0.428 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred] | 0.447 | 0.329 | 0.647 | 0.635 | 3.10 | - | - | - | 0.0 | 0.206 |
| Sharp image (upper reference) [detector fine-tuned: ft_blurred_s1] | 0.455 | 0.335 | 0.640 | 0.641 | 2.99 | - | - | - | 0.0 | 0.214 |
| Sharp image (upper reference) [detector fine-tuned: ft_sharp] | 0.555 | 0.432 | 0.808 | 0.632 | 3.93 | - | - | - | 0.0 | 0.315 |
| No restoration (blurred) | 0.241 | 0.169 | 0.365 | 0.472 | 3.40 | 29.27 | 0.921 | 0.120 | 0.0 | 0.000 |
| No restoration (blurred) [detector fine-tuned: ft_blurred] | 0.479 | 0.339 | 0.698 | 0.644 | 3.22 | 29.27 | 0.921 | - | 0.0 | 0.239 |
| No restoration (blurred) [detector fine-tuned: ft_blurred_s1] | 0.478 | 0.333 | 0.690 | 0.638 | 3.27 | 29.27 | 0.921 | - | 0.0 | 0.237 |
| No restoration (blurred) [detector fine-tuned: ft_sharp] | 0.157 | 0.102 | 0.284 | 0.532 | 2.09 | 29.27 | 0.921 | - | 0.0 | -0.084 |
| Classical: unsharp mask | 0.206 | 0.141 | 0.345 | 0.433 | 3.76 | 26.26 | 0.841 | 0.177 | 9.5 | -0.035 |
| Classical: Wiener (fixed kernel) | 0.207 | 0.140 | 0.291 | 0.489 | 2.53 | 23.18 | 0.629 | 0.386 | 252.0 | -0.034 |
| Small U-Net (L1) | 0.242 | 0.170 | 0.371 | 0.470 | 3.49 | 29.34 | 0.923 | 0.115 | 118.4 | 0.001 |
| NAFNet-16 (L1 only) | 0.240 | 0.168 | 0.366 | 0.467 | 3.48 | 29.31 | 0.922 | 0.116 | 228.9 | -0.001 |
| DeblurDet (full) | 0.250 | 0.177 | 0.371 | 0.476 | 3.41 | 29.33 | 0.921 | 0.113 | 229.6 | 0.009 |
| - without detection loss | 0.240 | 0.167 | 0.368 | 0.468 | 3.48 | 29.32 | 0.922 | 0.116 | 232.6 | -0.001 |
| - without frequency loss | 0.248 | 0.175 | 0.373 | 0.472 | 3.47 | 29.35 | 0.921 | 0.114 | 227.4 | 0.008 |
| - lambda_d = 0.01 | 0.240 | 0.168 | 0.367 | 0.470 | 3.46 | 29.32 | 0.922 | 0.116 | 229.9 | -0.001 |
| - lambda_d = 0.1 | 0.259 | 0.184 | 0.384 | 0.483 | 3.42 | 29.31 | 0.920 | 0.114 | 234.6 | 0.018 |
| - width 24 | 0.257 | 0.181 | 0.374 | 0.475 | 3.45 | 29.35 | 0.921 | 0.112 | 307.2 | 0.016 |
| ld050 | 0.248 | 0.174 | 0.374 | 0.473 | 3.47 | 29.30 | 0.921 | 0.115 | 223.7 | 0.007 |
| ld100 | 0.241 | 0.169 | 0.369 | 0.469 | 3.48 | 29.29 | 0.920 | 0.116 | 226.2 | 0.000 |
