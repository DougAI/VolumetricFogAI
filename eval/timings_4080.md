# RTX 4080 GPU timings (Release, neural mode)

GPU timestamp queries, running averages over ~20 s of the interactive scene. "before" = commit b36f89a, "after" = current fog-denoiser; both builds benchmarked interleaved in the same session (pass table: mean of 2 rounds per build; layer table: 1 round with per-layer timers, which add ~2-5 us of barrier/timestamp overhead).

## 1920x1080 (network at 960x540)

| pass | CoopMat before | CoopMat after | scalar before | scalar after |
|---|---|---|---|---|
| 1-spp ray march | 0.076 | 0.075 | 0.075 | 0.075 |
| reproject (Pass 2) | 0.033 | 0.033 | 0.033 | 0.033 |
| U-Net + KPCN | 0.498 | 0.273 | 0.539 | 0.447 |
| composite (bilateral 2x + blend) | 0.058 | 0.057 | 0.055 | 0.057 |
| **fog total** | **0.665** | **0.437** | **0.702** | **0.612** |

| layer | CoopMat before | CoopMat after | scalar before | scalar after |
|---|---|---|---|---|
| e1 | 0.0565 | 0.0336 | 0.0583 | 0.0487 |
| e2 | 0.0407 | 0.0183 | 0.0458 | 0.0263 |
| e3 | 0.0466 | 0.0191 | 0.0480 | 0.0338 |
| d3 | 0.0616 | 0.0339 | 0.0666 | 0.0567 |
| d2 | 0.1284 | 0.0694 | 0.1264 | 0.1280 |
| d1+head+kpcn | 0.1925 | 0.0998 | 0.2061 | 0.1556 |

## 1280x720 (network at 640x360)

| pass | CoopMat before | CoopMat after | scalar before | scalar after |
|---|---|---|---|---|
| 1-spp ray march | 0.041 | 0.042 | 0.042 | 0.042 |
| reproject (Pass 2) | 0.013 | 0.014 | 0.013 | 0.013 |
| U-Net + KPCN | 0.234 | 0.124 | 0.249 | 0.218 |
| composite (bilateral 2x + blend) | 0.019 | 0.017 | 0.020 | 0.017 |
| **fog total** | **0.308** | **0.197** | **0.325** | **0.290** |

| layer | CoopMat before | CoopMat after | scalar before | scalar after |
|---|---|---|---|---|
| e1 | 0.0268 | 0.0146 | 0.0276 | 0.0235 |
| e2 | 0.0191 | 0.0096 | 0.0215 | 0.0150 |
| e3 | 0.0231 | 0.0101 | 0.0234 | 0.0187 |
| d3 | 0.0335 | 0.0178 | 0.0345 | 0.0307 |
| d2 | 0.0644 | 0.0353 | 0.0619 | 0.0634 |
| d1+head+kpcn | 0.0740 | 0.0375 | 0.0807 | 0.0721 |

Before, d1 + head + KPCN were three dispatches (their sum is shown); after, they are one fused dispatch.
Changes: register epilogue on cooperative matrices with 16-pixel row tiles, groupshared depthwise halo, fused tail, fp16 depthwise arithmetic, 16 x 8 tiles on the cooperative-matrix path (see git log).
