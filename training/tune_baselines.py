"""Tune the non-neural baselines on TRAINING sequences only (never the validation split).

  temporal accumulation: alpha sweep (training/baseline.py run_baseline "temporal")
  froxel volume (engine): temporal blend sweep, from captures made with PO_FROXEL_BLEND=<b> into
                          <froxel-root>/b<b>/seq_XXXX/fNNNN_froxel.npy (see PoVulkan/PoFogCapture.h)

The tuned value is the one with the highest mean PSNR; SSIM / FLIP / temporal error are reported alongside.
Writes <out>/tuning.csv and <out>/tuning.json ({"temporal_alpha": a, "froxel_blend": b, ...}).

    python training/tune_baselines.py --data data/full --split training/checkpoints/strat12k/split.json \
        --sequences seq_0004 seq_0005 seq_0006 seq_0007 seq_0124 seq_0125 seq_0126 seq_0127 \
        --froxel-root data/froxel_tune --out eval
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from baseline import run_baseline
from dataset import load_capture
from evaluate import frame_metrics, seq_means

ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)


def load_froxel(root: Path, seq, device) -> list[torch.Tensor]:
    """Engine froxel output (already normalised rgb + T, full res) -> [1,4,H,W] per frame."""
    return [torch.from_numpy(np.load(root / seq.name / f"f{t:04d}_froxel.npy").astype(np.float32)).permute(2, 0, 1)[None].to(device)
            for t in range(seq.reference.shape[0])]


def mean_metrics(per_seq: list[dict]) -> dict:
    return {k: float(np.mean([m[k] for m in per_seq])) for k in ("psnr", "ssim", "flip", "temporal")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--split", default="training/checkpoints/strat12k/split.json")
    parser.add_argument("--sequences", nargs="+", required=True, help="training sequences to tune on")
    parser.add_argument("--froxel-root", default="data/froxel_tune")
    parser.add_argument("--out", default="eval")
    args = parser.parse_args()

    val = set(json.loads(Path(args.split).read_text())["val"])
    leaked = [s for s in args.sequences if s in val]
    if leaked:
        raise SystemExit(f"refusing to tune on validation sequences: {leaked}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = [load_capture(args.data, [n])[0] for n in args.sequences]
    refs = {s.name: [s.reference[t][None].to(device, torch.float32) for t in range(s.reference.shape[0])] for s in seqs}

    rows = []
    for alpha in ALPHAS:
        m = mean_metrics([seq_means(frame_metrics(run_baseline(s, "temporal", alpha, device), refs[s.name])) for s in seqs])
        rows.append({"method": "temporal", "parameter": "alpha", "value": alpha, **m})
        print(f"temporal alpha {alpha:<5} PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}  FLIP {m['flip']:.4f}  temporal {m['temporal']:.5f}", flush=True)
    froxel_root = Path(args.froxel_root)
    for d in sorted(froxel_root.glob("b*"), key=lambda p: float(p.name[1:])):
        blend = float(d.name[1:])
        m = mean_metrics([seq_means(frame_metrics(load_froxel(d, s, device), refs[s.name])) for s in seqs])
        rows.append({"method": "froxel", "parameter": "blend", "value": blend, **m})
        print(f"froxel blend {blend:<5} PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}  FLIP {m['flip']:.4f}  temporal {m['temporal']:.5f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    best = {m: max((r for r in rows if r["method"] == m), key=lambda r: r["psnr"]) for m in ("temporal", "froxel") if any(r["method"] == m for r in rows)}
    result = {"criterion": "max mean PSNR on training sequences", "sequences": args.sequences,
              "temporal_alpha": best["temporal"]["value"], "froxel_blend": best.get("froxel", {}).get("value")}
    (out / "tuning.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
