# Fog denoiser training pipeline

All scripts are run from the repository root or from `training/` (they import each other as plain modules).

| file | purpose |
|---|---|
| `dataset.py` | loads PoVulkan captures (`data/<capture>/seq_XXXX`), normalisation, Pass 2 reprojection mirror |
| `model.py` | recurrent KPCN U-Net (16->32->64, depthwise 3x3 + pointwise 1x1), kernel apply, temporal blend, bilateral upsample |
| `losses.py` | L1 on log1p-tonemapped output + temporal-gradient L1 |
| `metrics.py` | PSNR / SSIM / FLIP (optional) / temporal error on tonemapped rgb |
| `train.py` | unrolled-sequence training with AMP, checkpoints in `training/checkpoints` |
| `export.py` | fp16 weight blob + json manifest in cooperative-matrix tile layout, numpy verification |
| `baseline.py` | bilinear / bilateral / temporal-accumulation baselines |

Typical run (laptop smoke test):

    cd training
    python baseline.py --data ../data/pilot2 --sequences seq_0003
    python train.py --data ../data/pilot2 --iters 600 --eval-every 150 --out checkpoints/smoke
    python export.py --checkpoint checkpoints/smoke/latest.pt --out export/fog_unet --data ../data/pilot2

Capture data with the engine (see `PoVulkan/PoFogCapture.h`), e.g.

    set PO_RES=1280x720 & set PO_CAPTURE=data\train & set PO_CAPTURE_SEQS=200 & x64\Debug\PoVulkan.exe
