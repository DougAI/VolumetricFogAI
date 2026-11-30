"""Evaluation for the report: neural vs non-neural baselines on the held-out sequences.

Writes into --out (default eval/):
  metrics_per_frame.csv        seq, path, method, frame, psnr, ssim, flip, temporal (frame >= 1)
  metrics_per_sequence.csv     seq, path, method, psnr, ssim, flip, temporal (sequence means, as metrics.evaluate_sequence)
  metrics_summary.csv / .json  method means over all val sequences, and per camera path
  alpha_sweep.csv              temporal-accumulation baseline for several alphas (FLIP study)
  fig_crops.png                1-spp / bilateral / temporal / neural / reference crops: disocclusion, light shaft, ghosting
  fig_temporal_<seq>.png       per-frame temporal error (flicker vs reference) + PSNR on a fast-pan sequence
  fig_flip_study.png           temporal-baseline FLIP: per-frame curve, alpha sweep, FLIP maps on the ghosting crop
  flip_study.json              numbers behind fig_flip_study.png

All metrics are on the log1p-tonemapped normalised in-scattered radiance (metrics.py). Images in the
figures use the same tonemap, scaled by the reference's 99.5th percentile in each crop row.

Usage:
    python training/evaluate.py --data data/full --checkpoint training/checkpoints/full/latest.pt \
        --split training/checkpoints/full/split.json --out eval
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baseline import run_baseline
from dataset import full_frames, load_capture, tonemap
from metrics import flip, psnr, ssim
from model import FogUNet, RecurrentState, denoise_step

METHODS = ("bilinear", "bilateral", "temporal", "neural")
LABELS = {"bilinear": "1-spp (bilinear)", "bilateral": "1-spp (bilateral)", "temporal": "temporal accum.",
          "neural": "neural (ours)", "reference": "reference (128 spp)"}


@torch.no_grad()
def run_neural(net, seq, device):
    data = full_frames(seq, device)
    state = RecurrentState()
    outputs, masks = [], []
    for t in range(data["noisy"].shape[0]):
        frame = {k: v[t] for k, v in data.items() if k != "reference"}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            output, _, state, aux = denoise_step(net, frame, state)
        outputs.append(output.float())
        masks.append(aux["mask"].float())
    return outputs, masks


def frame_metrics(outputs, refs):
    rows = []
    for t, (o, r) in enumerate(zip(outputs, refs)):
        temporal = None
        if t > 0:
            do = tonemap(o[:, :3]) - tonemap(outputs[t - 1][:, :3])
            dr = tonemap(r[:, :3]) - tonemap(refs[t - 1][:, :3])
            temporal = torch.mean(torch.abs(do - dr)).item()
        rows.append({"frame": t, "psnr": psnr(o, r), "ssim": ssim(o, r), "flip": flip(o, r), "temporal": temporal})
    return rows


def seq_means(rows):
    out = {}
    for k in ("psnr", "ssim", "flip"):
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(vals) / len(vals) if vals else None
    temporal = [r["temporal"] for r in rows if r["temporal"] is not None]
    out["temporal"] = sum(temporal) / max(1, len(temporal))
    return out


def to_display(x: torch.Tensor, scale: float) -> np.ndarray:
    """[1,4,H,W] normalised radiance -> HxWx3 display image (log1p tonemap, scaled, gamma)."""
    img = torch.clamp(tonemap(x[0, :3]) / scale, 0, 1) ** (1 / 2.2)
    return img.permute(1, 2, 0).cpu().numpy()


def best_window(score: torch.Tensor, size: int) -> tuple[int, int]:
    """Top-left (y, x) of the size x size window with the largest summed score ([H, W])."""
    s = F.avg_pool2d(score[None, None], size, stride=8)[0, 0]
    idx = int(torch.argmax(s))
    y, x = divmod(idx, s.shape[1])
    return y * 8, x * 8


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--checkpoint", default="training/checkpoints/full/latest.pt")
    parser.add_argument("--split", default="training/checkpoints/full/split.json")
    parser.add_argument("--out", default="eval")
    parser.add_argument("--alpha", type=float, default=0.1, help="temporal baseline alpha")
    parser.add_argument("--crop", type=int, default=160, help="full-res crop size for the figures")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_names = json.loads(Path(args.split).read_text())["val"]
    net = FogUNet().to(device)
    net.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    net.eval()

    per_frame, per_seq = [], []
    cache = {}   # seq name -> dict(method -> outputs) kept only for figure candidates
    candidates = {"disocclusion": (-1.0, None), "shaft": (-1.0, None), "ghost": (-1.0, None)}
    for name in val_names:
        seq = load_capture(args.data, [name])[0]
        params = json.loads((Path(args.data) / name / "params.json").read_text())
        path = params["camera"]["path"]
        refs = [seq.reference[t][None].to(device, torch.float32) for t in range(seq.reference.shape[0])]
        outs = {m: run_baseline(seq, m, args.alpha, device) for m in ("bilinear", "bilateral", "temporal")}
        outs["neural"], masks = run_neural(net, seq, device)
        for m in METHODS:
            rows = frame_metrics(outs[m], refs)
            for r in rows:
                per_frame.append({"seq": name, "path": path, "method": m, **r})
            per_seq.append({"seq": name, "path": path, "method": m, **seq_means(rows)})
        print(name, path, "  ".join(f"{m} {per_seq[-4 + i]['psnr']:.2f}dB/{per_seq[-4 + i]['flip']:.4f}" for i, m in enumerate(METHODS)), flush=True)

        # figure candidates (scores on full-res frames, frame >= 2 so history exists)
        keep = False
        depth = seq.depth.to(device, torch.float32)
        for t in range(2, len(refs)):
            # geometric disocclusion: mask pixels away from the screen border (where a pan's history is merely
            # off-screen) next to geometry, in a window that has both geometry and fog structure
            mask_full = F.interpolate(masks[t], scale_factor=2, mode="nearest")[0, 0]
            border = torch.zeros_like(mask_full)
            border[64:-64, 64:-64] = 1.0
            geometry = (depth[t, 0] < 9.9).float()
            near_geometry = F.max_pool2d(geometry[None, None], 9, stride=1, padding=4)[0, 0]
            score_map = mask_full * border * near_geometry
            y, x = best_window(score_map, args.crop)
            window_geometry = float(geometry[y:y + args.crop, x:x + args.crop].mean())
            score = float(score_map[y:y + args.crop, x:x + args.crop].mean()) if 0.2 < window_geometry < 0.9 else 0.0
            if score > candidates["disocclusion"][0]:
                candidates["disocclusion"] = (score, (name, t, y, x)); keep = True
            ref_tm = tonemap(refs[t][0, :3]).mean(0)
            gy, gx = torch.gradient(ref_tm)
            grad = torch.sqrt(gx ** 2 + gy ** 2)
            y, x = best_window(grad, args.crop)
            score = float(grad[y:y + args.crop, x:x + args.crop].mean())
            if score > candidates["shaft"][0]:
                candidates["shaft"] = (score, (name, t, y, x)); keep = True
            err_t = (tonemap(outs["temporal"][t][0, :3]) - tonemap(refs[t][0, :3])).abs().mean(0)
            err_n = (tonemap(outs["neural"][t][0, :3]) - tonemap(refs[t][0, :3])).abs().mean(0)
            y, x = best_window(err_t - err_n, args.crop)
            score = float((err_t - err_n)[y:y + args.crop, x:x + args.crop].mean())
            if score > candidates["ghost"][0]:
                candidates["ghost"] = (score, (name, t, y, x)); keep = True
        if keep:
            cache[name] = {**{m: [o.cpu() for o in outs[m]] for m in METHODS}, "reference": [r.cpu() for r in refs]}
        needed = {c[1][0] for c in candidates.values() if c[1]}
        cache = {k: v for k, v in cache.items() if k in needed}

    write_csv(out_dir / "metrics_per_frame.csv", per_frame)
    write_csv(out_dir / "metrics_per_sequence.csv", per_seq)

    # summary: overall and per camera path
    summary = []
    for group in ["all"] + sorted({r["path"] for r in per_seq}):
        for m in METHODS:
            rows = [r for r in per_seq if r["method"] == m and (group == "all" or r["path"] == group)]
            summary.append({"group": group, "method": m, "sequences": len(rows),
                            **{k: sum(r[k] for r in rows) / len(rows) for k in ("psnr", "ssim", "flip", "temporal")}})
    write_csv(out_dir / "metrics_summary.csv", summary)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=1))
    for r in summary:
        print(f"{r['group']:9s} {r['method']:10s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}  FLIP {r['flip']:.4f}  temporal {r['temporal']:.5f}")

    # ---- crop grid
    cases = [("disocclusion", "disocclusion"), ("shaft", "light shaft"), ("ghost", "temporal ghosting")]
    columns = ["bilinear", "bilateral", "temporal", "neural", "reference"]
    c = args.crop
    fig, axes = plt.subplots(len(cases), len(columns), figsize=(3.0 * len(columns), 3.2 * len(cases)))
    crop_info = {}
    for row, (key, title) in enumerate(cases):
        name, t, y, x = candidates[key][1]
        crop_info[key] = {"seq": name, "frame": t, "y": y, "x": x, "size": c}
        ref = cache[name]["reference"][t][..., y:y + c, x:x + c]
        scale = max(float(torch.quantile(tonemap(ref[0, :3]).flatten(), 0.995)), 1e-3)
        for col, m in enumerate(columns):
            img = cache[name][m][t][..., y:y + c, x:x + c]
            ax = axes[row, col]
            ax.imshow(to_display(img, scale))
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(LABELS[m], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{title}\n{name} f{t}", fontsize=9)
            if m != "reference":
                p = psnr(img, ref)
                ax.text(0.02, 0.03, f"{p:.1f} dB", transform=ax.transAxes, color="white", fontsize=8,
                        bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))
    fig.tight_layout()
    fig.savefig(out_dir / "fig_crops.png", dpi=130)
    plt.close(fig)
    (out_dir / "fig_crops.json").write_text(json.dumps(crop_info, indent=1))

    # ---- temporal stability on the fast-pan sequence with the largest temporal-baseline flicker
    fast = [r for r in per_seq if r["path"] == "fast_pan" and r["method"] == "temporal"]
    target = max(fast, key=lambda r: r["temporal"])["seq"] if fast else val_names[0]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in METHODS:
        rows = [r for r in per_frame if r["seq"] == target and r["method"] == m]
        ax0.plot([r["frame"] for r in rows if r["temporal"] is not None], [r["temporal"] for r in rows if r["temporal"] is not None],
                 marker="o", ms=3, label=LABELS[m])
        ax1.plot([r["frame"] for r in rows], [r["psnr"] for r in rows], marker="o", ms=3, label=LABELS[m])
    ax0.set_xlabel("frame"); ax0.set_ylabel("temporal error |Δout − Δref| (tonemapped)"); ax0.set_yscale("log")
    ax0.set_title(f"flicker vs reference, {target} (fast pan)")
    ax1.set_xlabel("frame"); ax1.set_ylabel("PSNR (dB)"); ax1.set_title("per-frame PSNR")
    ax0.legend(fontsize=8); ax0.grid(alpha=0.3); ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_temporal_{target}.png", dpi=130)
    plt.close(fig)

    # ---- FLIP study of the temporal baseline
    # (1) mean FLIP per frame index over all val sequences
    frames = sorted({r["frame"] for r in per_frame})
    curve = {m: [float(np.mean([r["flip"] for r in per_frame if r["method"] == m and r["frame"] == f])) for f in frames] for m in METHODS}
    # (2) alpha sweep of the temporal baseline on 6 sequences (3 dolly, 3 fast pan)
    sweep_names = [n for n in val_names if json.loads((Path(args.data) / n / "params.json").read_text())["camera"]["path"] == "dolly"][:3] + \
                  [n for n in val_names if json.loads((Path(args.data) / n / "params.json").read_text())["camera"]["path"] == "fast_pan"][:3]
    sweep = []
    for alpha in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        vals = []
        for n in sweep_names:
            seq = load_capture(args.data, [n])[0]
            refs = [seq.reference[t][None].to(device, torch.float32) for t in range(seq.reference.shape[0])]
            vals.append(seq_means(frame_metrics(run_baseline(seq, "temporal", alpha, device), refs)))
        sweep.append({"alpha": alpha, **{k: float(np.mean([v[k] for v in vals])) for k in ("psnr", "ssim", "flip", "temporal")}})
    write_csv(out_dir / "alpha_sweep.csv", sweep)
    # (3) FLIP maps on the ghosting crop
    import flip_evaluator
    name, t, y, x = candidates["ghost"][1]
    ref = cache[name]["reference"][t][..., y:y + c, x:x + c]
    scale = max(float(torch.quantile(tonemap(ref[0, :3]).flatten(), 0.995)), 1e-3)
    def ldr(img):
        return torch.clamp(tonemap(img[0, :3]), 0, 1).permute(1, 2, 0).numpy()
    maps = {}
    for m in ("temporal", "neural"):
        fmap, fmean, _ = flip_evaluator.evaluate(ldr(ref), ldr(cache[name][m][t][..., y:y + c, x:x + c]), "LDR")
        maps[m] = (np.squeeze(fmap), float(fmean))

    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 5)
    ax = fig.add_subplot(gs[0, 0:2])
    for m in METHODS:
        ax.plot(frames, curve[m], marker="o", ms=3, label=LABELS[m])
    ax.set_xlabel("frame in sequence"); ax.set_ylabel("mean FLIP"); ax.set_title("FLIP per frame (20 val sequences)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[0, 2:4])
    ax.plot([s["alpha"] for s in sweep], [s["flip"] for s in sweep], marker="o", label="FLIP")
    ax.set_xscale("log"); ax.set_xlabel("temporal baseline α"); ax.set_ylabel("FLIP"); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot([s["alpha"] for s in sweep], [s["psnr"] for s in sweep], marker="s", color="tab:red", label="PSNR")
    ax2.set_ylabel("PSNR (dB)", color="tab:red")
    ax.set_title("temporal baseline α sweep (6 val seqs)")
    for i, (key, img) in enumerate([("temporal", cache[name]["temporal"][t]), ("neural", cache[name]["neural"][t]), ("reference", cache[name]["reference"][t])]):
        a = fig.add_subplot(gs[1, i])
        a.imshow(to_display(img[..., y:y + c, x:x + c], scale)); a.set_xticks([]); a.set_yticks([])
        a.set_title(LABELS[key], fontsize=10)
    for i, m in enumerate(("temporal", "neural")):
        a = fig.add_subplot(gs[1, 3 + i])
        a.imshow(maps[m][0], cmap="magma", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"FLIP map {m} ({maps[m][1]:.3f})", fontsize=10)
    fig.suptitle(f"Temporal-baseline FLIP study — ghosting crop {name} f{t}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_flip_study.png", dpi=120)
    plt.close(fig)
    (out_dir / "flip_study.json").write_text(json.dumps({
        "flip_per_frame": {"frames": frames, **curve}, "alpha_sweep": sweep, "alpha_sweep_sequences": sweep_names,
        "ghost_crop": crop_info["ghost"], "ghost_crop_flip": {m: maps[m][1] for m in maps}}, indent=1))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
