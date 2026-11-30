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
import queue
import threading
import time
from pathlib import Path

import torch

from dataset import SequenceCrops, full_frames, lazy_capture, load_capture, sequence_dirs
from losses import FogLoss
from metrics import evaluate_sequence
from model import FogUNet, RecurrentState, denoise_step


class Prefetcher:
    """Background threads that keep a queue of CPU batches full (lazy crops are disk-bound; numpy file reads
    release the GIL). Each worker has its own SequenceCrops so the random streams stay independent."""

    def __init__(self, sequences, window: int, crop: int, batch: int, seed: int, workers: int, depth: int = 16):
        self.queue = queue.Queue(maxsize=depth)
        self.threads = []
        for w in range(workers):
            crops = SequenceCrops(sequences, window, crop, seed=seed * 1000 + w)
            t = threading.Thread(target=self._run, args=(crops, batch), daemon=True)
            t.start()
            self.threads.append(t)

    def _run(self, crops, batch):
        while True:
            self.queue.put(crops.sample(batch, "cpu"))

    def sample(self, batch: int, device):
        return {k: v.to(device, non_blocking=True) for k, v in self.queue.get().items()}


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
    keys = ("psnr", "ssim", "flip", "temporal")
    return {k: (sum(r[k] for r in results.values()) / len(results) if all(r[k] is not None for r in results.values()) else None)
            for k in keys}


def format_metrics(m: dict) -> str:
    flip = f"{m['flip']:.4f}" if m.get("flip") is not None else "n/a"
    return f"PSNR {m['psnr']:.2f} dB  SSIM {m['ssim']:.4f}  FLIP {flip}  temporal {m['temporal']:.5f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pilot2")
    parser.add_argument("--val", nargs="*", default=["seq_0003"], help="held-out sequence names")
    parser.add_argument("--val-frac", type=float, default=0.0,
                        help="if > 0, hold out every round(1/frac)-th sequence instead of --val")
    parser.add_argument("--val-per-path", type=int, default=0,
                        help="if > 0, hold out K sequences per camera path type (stratified; overrides --val-frac / --val)")
    parser.add_argument("--lazy", action="store_true",
                        help="memory-map training sequences instead of loading them (captures larger than RAM)")
    parser.add_argument("--workers", type=int, default=0, help="background threads prefetching batches (use with --lazy)")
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
    names = [p.name for p in sequence_dirs(args.data)]
    if args.val_per_path > 0:
        # stratified by camera path: K sequences per path type, evenly spread over that path's sequences
        by_path = {}
        for n in names:
            path = json.loads((Path(args.data) / n / "params.json").read_text())["camera"]["path"]
            by_path.setdefault(path, []).append(n)
        val_names = sorted(group[int((j + 0.5) * len(group) / args.val_per_path)]
                           for group in by_path.values() for j in range(min(args.val_per_path, len(group))))
    elif args.val_frac > 0:
        step = max(1, round(1.0 / args.val_frac))
        val_names = names[step - 1::step]
    else:
        val_names = [n for n in names if n in args.val]
    train_names = [n for n in names if n not in val_names] or names
    loader = lazy_capture if args.lazy else load_capture
    train = loader(args.data, train_names)
    val = load_capture(args.data, val_names) if val_names else []
    print(f"train: {len(train)} sequences{' (lazy)' if args.lazy else ''}  val: {val_names}  device: {device}  amp: {autocast}")

    net = FogUNet().to(device)
    print(f"parameters: {sum(p.numel() for p in net.parameters())}")
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.iters)
    scaler = torch.amp.GradScaler("cuda", enabled=autocast)
    loss_fn = FogLoss(w_temporal=args.w_temporal)
    if args.workers > 0:
        crops = Prefetcher(train, args.window, args.crop, args.batch, args.seed, args.workers)
    else:
        crops = SequenceCrops(train, args.window, args.crop, seed=args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "split.json").write_text(json.dumps({"train": train_names, "val": val_names}, indent=1))

    log = []
    start = time.time()
    if val:
        metrics = validate(net, val, device, autocast)
        print(f"iter 0  val {format_metrics(metrics)}", flush=True)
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
            print(f"iter {it:5d}  loss {running:.5f}  (spatial {parts['spatial']:.5f} temporal {parts['temporal']:.5f})  {time.time() - start:.0f}s", flush=True)
        if val and (it % args.eval_every == 0 or it == args.iters):
            metrics = validate(net, val, device, autocast)
            print(f"iter {it}  val {format_metrics(metrics)}  {time.time() - start:.0f}s", flush=True)
            log.append({"iter": it, "loss": running, **metrics})
            (out_dir / "log.json").write_text(json.dumps(log, indent=1))
            torch.save({"model": net.state_dict(), "iter": it, "args": vars(args)}, out_dir / "latest.pt")
    torch.save({"model": net.state_dict(), "iter": args.iters, "args": vars(args)}, out_dir / "latest.pt")
    (out_dir / "log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {time.time() - start:.0f}s -> {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
