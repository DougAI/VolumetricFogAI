"""Compare the engine's neural fog passes (PoVulkan replay/dump mode) against PyTorch.

    1. Engine:  set PO_RES=1280x720 PO_REPLAY=data/pilot2/seq_0003 PO_REPLAY_OUT=data/replay/seq_0003_neural
                x64/Debug/PoVulkan.exe      (from PoVulkan/, writes fNNNN_{x,head,warped,history,hidden,depth_half,fog_full}.npy)
    2. Python:  python training/compare_engine.py --capture data/pilot2/seq_0003 --engine data/replay/seq_0003_neural
                --weights training/export/fog_unet

The PyTorch model is rebuilt FROM THE EXPORTED BLOB (inverse of export.py's tiling), so both sides use
bit-identical fp16 weights. Two comparisons per frame:
  * end-to-end: PyTorch runs the whole recurrent pipeline on the captured inputs (its own history) and
    every stage is compared with the engine's dump (errors include fp16 storage of history/hidden and
    fp16 activations in the engine);
  * network-only: the engine's own input X is fed to the PyTorch network and its head is compared with
    the engine's head (isolates the U-Net implementation from Pass 2 / recurrence).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
_ = np.ones((2, 2)) @ np.ones((2, 2))  # see export.py: numpy BLAS before torch CPU kernels on Windows
import torch

import dataset as D
import model as M


def load_from_blob(prefix: str) -> M.FogUNet:
    manifest = json.loads(Path(prefix + ".json").read_text())
    blob = np.fromfile(prefix + ".bin", dtype="<f2").astype(np.float32)
    net = M.FogUNet()
    layers = {l["name"]: l for l in manifest["layers"]}
    T = 16

    def pointwise(layer):
        co_t, ci_t = layer["cout_tiles"], layer["cin_tiles"]
        tiles = blob[layer["pw_weight"]:layer["pw_weight"] + co_t * ci_t * T * T].reshape(co_t, ci_t, T, T)  # [coT, ciT, k, n]
        w = tiles.transpose(0, 3, 1, 2).reshape(co_t * T, ci_t * T)                                       # [cout, cin]
        return w[:layer["cout"], :layer["cin"]]

    with torch.no_grad():
        for name, module in net.layers():
            l = layers[name]
            c = l["cin"]
            module.depthwise.weight.copy_(torch.from_numpy(blob[l["dw_weight"]:l["dw_weight"] + c * 9].reshape(c, 1, 3, 3)))
            module.depthwise.bias.copy_(torch.from_numpy(blob[l["dw_bias"]:l["dw_bias"] + c]))
            module.pointwise.weight.copy_(torch.from_numpy(pointwise(l)).reshape(l["cout"], l["cin"], 1, 1))
            module.pointwise.bias.copy_(torch.from_numpy(blob[l["pw_bias"]:l["pw_bias"] + l["cout"]]))
        h = layers["head"]
        net.head.weight.copy_(torch.from_numpy(pointwise(h)).reshape(16, 16, 1, 1))
        net.head.bias.copy_(torch.from_numpy(blob[h["pw_bias"]:h["pw_bias"] + 16]))
    return net


def nchw(a: np.ndarray, device) -> torch.Tensor:
    t = torch.from_numpy(a.astype(np.float32))
    t = t[None, None] if t.ndim == 2 else t.permute(2, 0, 1)[None]
    return t.to(device)


def stats(engine: torch.Tensor, ref: torch.Tensor) -> dict:
    d = (engine - ref).abs()
    return {"max": d.max().item(), "mean": d.mean().item(), "ref_absmax": ref.abs().max().item()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", default="data/pilot2/seq_0003")
    parser.add_argument("--engine", default="data/replay/seq_0003_neural")
    parser.add_argument("--weights", default="training/export/fog_unet")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--fp32", action="store_true", help="run the PyTorch network in fp32 instead of fp16 autocast")
    parser.add_argument("--captured-depth-half", action="store_true", help="use the capture's depth_half instead of deriving it like the replay")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = device.type == "cuda" and not args.fp32
    net = load_from_blob(args.weights).to(device).eval()
    seq = D.load_sequence(Path(args.capture))
    frames = D.full_frames(seq, device)
    engine_dir = Path(args.engine)

    state = M.RecurrentState()
    report = []
    for t in range(args.frames):
        e = {k: nchw(np.load(engine_dir / f"f{t:04d}_{k}.npy"), device)
             for k in ("x", "head", "warped", "history", "hidden", "depth_half", "fog_full")}
        frame = {k: v[t] for k, v in frames.items() if k != "reference"}

        # ---- PyTorch end-to-end (mirrors model.denoise_step, keeping the intermediates)
        noisy = frame["noisy"]
        # The replay reconstructs D32 depth from the captured fp16 linear depth, so its half-res depth is the
        # nearest of the fp16 full-res values (the live engine uses the exact depth, like the capture's depth_half).
        depth_half = frame["depth_half"] if args.captured_depth_half else -torch.nn.functional.max_pool2d(-frame["depth"], 2)
        n, _, h, w = noisy.shape
        motion_half = D.half_res_motion(frame["motion"], frame["depth"])
        prev_history = state.history if state.history is not None else torch.zeros(n, 4, h, w, device=device)
        prev_hidden = state.hidden if state.hidden is not None else torch.zeros(n, 4, h, w, device=device)
        (warped, warped_hidden), mask = D.reproject(motion_half, depth_half, state.depth_half, [prev_history, prev_hidden])
        x = M.build_input(noisy, depth_half, motion_half, warped, mask, warped_hidden)
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            head = net(x)
        kernel, alpha, hidden = M.decode_head(head.float(), mask)
        blended = alpha * M.apply_kernel3x3(noisy, kernel) + (1.0 - alpha) * warped
        output = M.bilateral_upsample(blended, depth_half, frame["depth"])
        state = M.RecurrentState()
        state.history, state.hidden, state.depth_half = blended, hidden, depth_half

        # ---- network only: engine X through the PyTorch network
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            head_from_engine_x = net(e["x"]).float()

        # ---- reconstruction only: engine head / warped history / mask through the PyTorch KPCN + upsample
        k_e, a_e, _ = M.decode_head(e["head"], e["x"][:, 9:10])
        blended_from_engine = a_e * M.apply_kernel3x3(noisy, k_e) + (1.0 - a_e) * e["warped"]
        output_from_engine = M.bilateral_upsample(e["history"], e["depth_half"], frame["depth"])

        mask_agree = (e["x"][:, 9:10] == mask).float().mean().item()
        row = {
            "frame": t,
            "mask_agreement": mask_agree,
            "depth_half": stats(e["depth_half"], depth_half),
            "x": stats(e["x"], x),
            "x_excluding_mask_disagreements": stats(e["x"] * (e["x"][:, 9:10] == mask), x * (e["x"][:, 9:10] == mask)),
            "head_network_only": stats(e["head"], head_from_engine_x),
            "head": stats(e["head"], head.float()),
            "warped": stats(e["warped"], warped),
            "history": stats(e["history"], blended),
            "hidden": stats(e["hidden"], hidden),
            "fog_full": stats(e["fog_full"], output),
            "history_reconstruction_only": stats(e["history"], blended_from_engine),
            "fog_full_upsample_only": stats(e["fog_full"], output_from_engine),
        }
        report.append(row)
        print(f"frame {t}: mask agree {mask_agree:.5f} | " + " | ".join(
            f"{k} max {row[k]['max']:.2e} mean {row[k]['mean']:.2e}" for k in
            ("x", "head_network_only", "history_reconstruction_only", "fog_full_upsample_only", "fog_full")))

    out = engine_dir / "compare_report.json"
    out.write_text(json.dumps(report, indent=1))
    worst = {k: max(r[k]["max"] for r in report) for k in report[0] if isinstance(report[0][k], dict)}
    mean = {k: sum(r[k]["mean"] for r in report) / len(report) for k in report[0] if isinstance(report[0][k], dict)}
    print("worst max abs error per stage:", json.dumps({k: float(f"{v:.3e}") for k, v in worst.items()}))
    print("mean abs error per stage:     ", json.dumps({k: float(f"{v:.3e}") for k, v in mean.items()}))
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
