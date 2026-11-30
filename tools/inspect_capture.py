"""Sanity-check and visualise a PoVulkan fog capture.

Usage:
    python tools/inspect_capture.py <capture_dir> [--out mosaic.png] [--seq 0] [--frame 0]

Checks every frame's .npy files (shapes, dtypes, NaN/Inf, value ranges), prints statistics, and
writes a mosaic of one frame: noisy (nearest-upsampled) composite, reference, |difference|,
linear depth and motion.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(seq_dir: Path, frame: int, name: str) -> np.ndarray:
    return np.load(seq_dir / f"f{frame:04d}_{name}.npy")


def to_u8(img: np.ndarray) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0) ** (1.0 / 2.2)
    return (img * 255.0 + 0.5).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seq", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.capture_dir)
    seqs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("seq_"))
    problems = 0
    for seq in seqs:
        params = json.loads((seq / "params.json").read_text())
        w, h = params["resolution"]
        hw, hh = params["half_resolution"]
        frames = params["frames"]
        expected = {"noisy": (hh, hw, 4), "depth": (h, w), "depth_half": (hh, hw), "motion": (h, w, 2), "reference": (h, w, 4)}
        conv = [f.get("rel_l1_snapshot_vs_full_rgb", f.get("rel_l1_half_vs_full_rgb", 0.0)) for f in frames]
        mot = []
        for f in frames:
            for name, shape in expected.items():
                a = load(seq, f["frame"], name)
                if a.dtype != np.float16 or a.shape != shape or not np.isfinite(a).all():
                    print(f"  PROBLEM {seq.name} f{f['frame']} {name}: dtype={a.dtype} shape={a.shape} finite={np.isfinite(a).all()}")
                    problems += 1
            m = load(seq, f["frame"], "motion").astype(np.float32)
            mot.append(np.abs(m).mean() * np.array([w, h]).mean())
        ref = load(seq, frames[0]["frame"], "reference").astype(np.float32)
        noisy = load(seq, frames[0]["frame"], "noisy").astype(np.float32)
        print(f"{seq.name}: {len(frames)} frames, camera={params['camera']['path']}, "
              f"ref rgb mean={ref[..., :3].mean():.4f} T mean={ref[..., 3].mean():.3f}, "
              f"noisy rgb mean={noisy[..., :3].mean():.4f}, mean |motion|={np.mean(mot):.2f} px/frame, "
              f"rel L1 snapshot vs spp: {np.mean(conv):.5f}")
    print(f"{len(seqs)} sequences checked, {problems} problems")

    if args.out:
        seq = seqs[args.seq]
        f = args.frame
        ref = load(seq, f, "reference").astype(np.float32)
        noisy = load(seq, f, "noisy").astype(np.float32)
        noisy_up = noisy.repeat(2, axis=0).repeat(2, axis=1)[: ref.shape[0], : ref.shape[1]]
        depth = load(seq, f, "depth").astype(np.float32)
        motion = load(seq, f, "motion").astype(np.float32)
        diff = np.abs(noisy_up[..., :3] - ref[..., :3]).mean(axis=2, keepdims=True).repeat(3, axis=2) * 8.0
        dvis = (1.0 - np.clip(depth / depth.max(), 0, 1))[..., None].repeat(3, axis=2)
        mvis = np.concatenate([0.5 + motion * 200.0, np.full_like(motion[..., :1], 0.5)], axis=2)
        top = np.concatenate([noisy_up[..., :3], ref[..., :3], diff], axis=1)
        bottom = np.concatenate([dvis, mvis, ref[..., 3:].repeat(3, axis=2)], axis=1)
        mosaic = to_u8(np.concatenate([top, bottom], axis=0))
        Image.fromarray(mosaic).resize((mosaic.shape[1] // 2, mosaic.shape[0] // 2)).save(args.out)
        print(f"wrote {args.out}: [noisy 1spp (nearest up) | reference | 8x|diff|] / [depth | motion x200 | reference T]")


if __name__ == "__main__":
    main()
