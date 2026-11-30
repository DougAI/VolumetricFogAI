# Evaluation results (RTX 4080)

Produced by `training/evaluate.py` (metrics, figures), `tools/bench_fog.ps1` + `tools/timing_tables.py` (timings) and
`tools/record_demo.py` (video). The model is `training/checkpoints/full/latest.pt`: 24k iterations on 180 sequences of
`data/full` (200 × 16 frames, 720p, 128 spp reference). The 20 held-out sequences are every 10th one (`split.json`).
Because the camera path cycles with the sequence index, the held-out set contains only **dolly** and **fast pan** paths.
Metrics are computed on log1p-tonemapped, normalised in-scattered radiance (`training/metrics.py`).
"temporal" is the mean `|Δoutput − Δreference|` between consecutive frames, a flicker measure.

## Accuracy on the 20 held-out sequences (`metrics_summary.csv`, per sequence: `metrics_per_sequence.csv`)

| method | PSNR (dB) | SSIM | FLIP | temporal |
|---|---|---|---|---|
| 1-spp, bilinear upsample | 42.03 | 0.9454 | 0.0240 | 0.00847 |
| 1-spp, bilateral upsample | 42.64 | 0.9462 | 0.0235 | 0.00841 |
| temporal accumulation (α = 0.1) | 47.10 | 0.9889 | 0.0243 | 0.00233 |
| **neural (ours)** | **54.83** | **0.9980** | **0.0114** | **0.00125** |

By camera path, neural vs temporal accumulation:
- dolly: 55.70 vs 46.62 dB, FLIP 0.0118 vs 0.0306
- fast pan: 53.96 vs 47.57 dB, FLIP 0.0111 vs 0.0179

Neural has the highest PSNR on all 20 sequences.

## Figures

* `fig_crops.png`: 160 px crops from three cases: a geometric disocclusion (seq_0059 f15), light shafts behind the
  pillars (seq_0099 f15) and the worst temporal-accumulation ghosting relative to neural (seq_0039 f15). Columns are
  1-spp bilinear, 1-spp bilateral, temporal, neural and reference, with crop PSNR in each panel. The crops are picked
  automatically, and their positions are in `fig_crops.json`.
* `fig_temporal_seq_0039.png`: per-frame flicker and PSNR on the fast-pan sequence where temporal accumulation flickers
  most. Neural stays at about 50 dB from frame 2 on. Temporal accumulation peaks at frame 3 (40.4 dB), then decays below
  plain 1-spp by frame 12 as stale history builds up.
* `fig_flip_study.png` / `flip_study.json` / `alpha_sweep.csv`: why temporal accumulation has a worse FLIP than bilinear
  despite a 5 dB higher PSNR:
  1. Its mean FLIP drops at frames 1–2 (noise averaged away), then rises steadily to 0.027 by frame 10. That is lag and
     ghosting: the in-scattered radiance changes over time (the camera moves relative to the anisotropic phase function,
     and the fog density and sky animate), and reprojection cannot model that. An exponential average keeps about 1/α
     frames of stale signal, which shows up as displaced, smeared shaft edges that FLIP weights heavily. This is the
     most likely explanation from the curves and crops, not a controlled experiment.
  2. It is worse on dolly than on fast pan (FLIP 0.0306 vs 0.0179). Under a dolly the history stays valid almost
     everywhere, so the stale signal is never reset. A fast pan disoccludes more often.
  3. The α sweep (6 sequences) shows α = 0.1 is not the best setting: α ≈ 0.3 gives the best PSNR (49.6 dB) and α ≈ 0.3–0.5
     the best FLIP (0.017). Neural still leads clearly against the tuned baseline (54.8 dB / 0.011 over all 20 sequences).
  4. The FLIP maps on the ghosting crop: 0.227 for temporal vs 0.017 for neural.

## Performance (`timings_4080.md`, `timings_4080.csv`)

Fog pipeline (1-spp march + reprojection + U-Net/KPCN + composite), Release, GPU timestamps:

| | before (b36f89a) | after |
|---|---|---|
| 1080p, cooperative matrices | 0.665 ms | **0.437 ms** |
| 1080p, scalar fp16 | 0.702 ms | 0.612 ms |
| 720p, cooperative matrices | 0.308 ms | **0.197 ms** |
| 720p, scalar fp16 | 0.325 ms | 0.290 ms |

## Demo

`demo_neural.mp4` (gitignored, ~15 MB): 25 s of the live renderer in neural mode on the orbit camera path at
1280 × 720 internal resolution, with the ImGui timing overlay. Recorded with `tools/record_demo.py`: the window is kept
topmost and its client area grabbed from the screen at about 13 fps, then encoded at 30 fps with held frames.
