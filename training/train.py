"""Train the recurrent KPCN U-Net on captured fog sequences.

Short unrolled windows (default 8 frames) with random half-res crops; the recurrent state (history,
hidden state, previous depth) starts empty at the first frame of each window, exactly as after a camera
cut in the engine. Mixed precision (fp16 autocast for the network, fp32 reconstruction) + GradScaler.

Usage (smoke test on the laptop):
    python training/train.py --data data/pilot2 --iters 400 --val seq_0003
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from dataset import SequenceCrops, full_frames, load_capture
from losses import FogLoss
from metrics import evaluate_sequence
from model import FogUNet, RecurrentState, denoise_step


def unroll(net, frames: dict, autocast: bool):
    state = RecurrentState()
    outputs = []
    for t in range(frames["noisy"].shape[0]):
        frame = {k: v[t] for k, v in frames.items() if k != "reference"}
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            output, _, state, _ = denoise_step(net, frame, state)
        outputs.append(output.float())
    return outputs


@torch.no_grad()
def validate(net, sequences, device, autocast: bool) -> dict:
    net.eval()
    results = {}
    for seq in sequences:
        frames = full_frames(seq, device)
        outputs = unroll(net, frames, autocast)
        refs = [frames["reference"][t] for t in range(len(outputs))]
        results[seq.name] = evaluate_sequence(outputs, refs)
    net.train()
    keys = ("psnr", "ssim", "temporal")
    return {k: sum(r[k] for r in results.values()) / len(results) for k in keys}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pilot2")
    parser.add_argument("--val", nargs="*", default=["seq_0003"], help="held-out sequence names")
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--crop", type=int, default=96, help="half-res crop size (multiple of 4)")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--w-temporal", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--out", default="training/checkpoints")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = device.type == "cuda" and not args.no_amp
    sequences = load_capture(args.data)
    val = [s for s in sequences if s.name in args.val]
    train = [s for s in sequences if s.name not in args.val] or sequences
    print(f"train: {[s.name for s in train]}  val: {[s.name for s in val]}  device: {device}  amp: {autocast}")

    net = FogUNet().to(device)
    print(f"parameters: {sum(p.numel() for p in net.parameters())}")
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.iters)
    scaler = torch.amp.GradScaler("cuda", enabled=autocast)
    loss_fn = FogLoss(w_temporal=args.w_temporal)
    crops = SequenceCrops(train, args.window, args.crop, seed=args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log = []
    start = time.time()
    if val:
        metrics = validate(net, val, device, autocast)
        print(f"iter 0  val PSNR {metrics['psnr']:.2f} dB  SSIM {metrics['ssim']:.4f}  temporal {metrics['temporal']:.5f}")
        log.append({"iter": 0, **metrics})
    running = None
    for it in range(1, args.iters + 1):
        batch = crops.sample(args.batch, device)
        outputs = unroll(net, batch, autocast)
        refs = [batch["reference"][t] for t in range(args.window)]
        loss, parts = loss_fn(outputs, refs)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running = loss.item() if running is None else 0.95 * running + 0.05 * loss.item()
        if it % 20 == 0:
            print(f"iter {it:5d}  loss {running:.5f}  (spatial {parts['spatial']:.5f} temporal {parts['temporal']:.5f})  {time.time() - start:.0f}s")
        if val and (it % args.eval_every == 0 or it == args.iters):
            metrics = validate(net, val, device, autocast)
            print(f"iter {it}  val PSNR {metrics['psnr']:.2f} dB  SSIM {metrics['ssim']:.4f}  temporal {metrics['temporal']:.5f}")
            log.append({"iter": it, "loss": running, **metrics})
            torch.save({"model": net.state_dict(), "iter": it, "args": vars(args)}, out_dir / "latest.pt")
    torch.save({"model": net.state_dict(), "iter": args.iters, "args": vars(args)}, out_dir / "latest.pt")
    (out_dir / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {time.time() - start:.0f}s -> {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
