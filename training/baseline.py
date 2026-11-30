"""Non-neural baselines + metric report.

  bilinear   : half-res 1-spp fog, plain bilinear 2x upsample (what the engine composite does today)
  bilateral  : 1-spp fog, depth-aware bilateral upsample (same op the network uses)
  temporal   : temporal accumulation (exponential moving average, fixed alpha) with the same Pass 2
               reprojection + disocclusion reset (alpha = 1 where the history is invalid), then the
               bilateral upsample. This is the classic TAA-style volumetric fog filter.

Usage:
    python training/baseline.py --data data/pilot2 [--alpha 0.1] [--sequences seq_0003]
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from dataset import full_frames, half_res_motion, load_capture, reproject, sequence_dirs
from metrics import evaluate_sequence
from model import bilateral_upsample


@torch.no_grad()
def run_baseline(seq, method: str, alpha: float, device) -> list[torch.Tensor]:
    data = full_frames(seq, device)
    outputs = []
    history = prev_depth = None
    for t in range(data["noisy"].shape[0]):
        noisy, depth_half, depth = data["noisy"][t], data["depth_half"][t], data["depth"][t]
        if method == "bilinear":
            outputs.append(F.interpolate(noisy, scale_factor=2, mode="bilinear", align_corners=False))
            continue
        if method == "bilateral":
            outputs.append(bilateral_upsample(noisy, depth_half, depth))
            continue
        motion_half = half_res_motion(data["motion"][t], depth)
        prev = history if history is not None else torch.zeros_like(noisy)
        (warped,), mask = reproject(motion_half, depth_half, prev_depth, [prev])
        a = torch.maximum(torch.full_like(mask, alpha), mask)
        history = a * noisy + (1 - a) * warped
        prev_depth = depth_half
        outputs.append(bilateral_upsample(history, depth_half, depth))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pilot2")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--sequences", nargs="*", default=None)
    parser.add_argument("--split", default=None, help="split.json from train.py: evaluate its 'val' sequences")
    parser.add_argument("--out", default=None, help="write the full report as json")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = args.sequences
    if args.split:
        with open(args.split) as f:
            names = json.load(f)["val"]
    report = {}
    for method in ("bilinear", "bilateral", "temporal"):
        per_seq = {}
        # one sequence in memory at a time (a full capture does not fit in RAM)
        for seq in (load_capture(args.data, [n])[0] for n in (names or [p.name for p in sequence_dirs(args.data)])):
            outputs = run_baseline(seq, method, args.alpha, device)
            refs = [seq.reference[t][None].to(device, torch.float32) for t in range(len(outputs))]
            per_seq[seq.name] = evaluate_sequence(outputs, refs)
        mean = {k: (sum(v[k] for v in per_seq.values()) / len(per_seq) if all(v[k] is not None for v in per_seq.values()) else None)
                for k in ("psnr", "ssim", "flip", "temporal")}
        report[method] = {"mean": mean, "sequences": per_seq}
        flip_text = f"{mean['flip']:.4f}" if mean["flip"] is not None else "n/a"
        print(f"{method:10s} PSNR {mean['psnr']:.2f} dB  SSIM {mean['ssim']:.4f}  FLIP {flip_text}  temporal {mean['temporal']:.5f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
