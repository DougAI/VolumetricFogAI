"""Export the trained FogUNet as ONE fp16 weight blob + a json manifest for the Slang inference pass,
and verify it with a numpy forward pass that reads ONLY the blob + manifest.

Blob layout (little-endian IEEE fp16, offsets in halves, every section 256-half aligned so each 16x16
tile starts on a 512-byte boundary):

  per DSConv layer (e1, e2, e3, d3, d2, d1):
    dw_weight  [Cin][9]          depthwise 3x3, k = ky*3 + kx (ky, kx = 0..2 <-> offsets -1..+1)
    dw_bias    [Cin]
    pw_weight  tiles             1x1 pointwise, see below
    pw_bias    [CoutPadded]
  head (pointwise 16 -> 16):
    pw_weight  tiles, pw_bias [16]

Pointwise tiles (cooperative-matrix friendly):
  The 1x1 conv over a tile of 16 pixels is   Out[16 px, Cout] = In[16 px, Cin] x W^T[Cin, Cout].
  In the shader A = activations (M = 16 pixels x K = 16 input channels, from groupshared memory),
  B = weights (K = 16 input channels x N = 16 output channels), C/Result = 16 px x 16 output channels.
  B tiles are stored for (coutTile, cinTile) in that order (cinTile fastest):
      tile_offset = pw_weight + (coutTile * cinTiles + cinTile) * 256
      tile[k][n]  = W[coutTile*16 + n, cinTile*16 + k]   (row-major, row = input channel, stride 16)
  so   coopMatLoad<half, 16, 16, MatrixB>(weights, tile_offset, stride = 16, RowMajor)   reads B directly,
  and Result(coutTile) = sum over cinTile of A(cinTile) x B(coutTile, cinTile)   (+ bias, LeakyReLU).
  Channels are zero-padded to multiples of 16 (all FogUNet layers are already 16/32/64).

Usage:
    python training/export.py --checkpoint training/checkpoints/smoke/latest.pt --out training/export/fog_unet
    -> fog_unet.bin, fog_unet.json, and a verification report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
# Initialise numpy's BLAS/OpenMP before torch's CPU kernels: on Windows the opposite order aborts with a
# duplicate libiomp5md.dll error when both are used in one process.
_ = np.ones((2, 2)) @ np.ones((2, 2))
import torch

import dataset as D
import model as M

TILE = 16
ALIGN = 256


def _pad16(n: int) -> int:
    return (n + TILE - 1) // TILE * TILE


class BlobWriter:
    def __init__(self):
        self.chunks: list[np.ndarray] = []
        self.size = 0

    def add(self, array: np.ndarray) -> int:
        pad = (-self.size) % ALIGN
        if pad:
            self.chunks.append(np.zeros(pad, dtype=np.float16))
            self.size += pad
        offset = self.size
        flat = np.ascontiguousarray(array, dtype=np.float16).ravel()
        self.chunks.append(flat)
        self.size += flat.size
        return offset

    def blob(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float16)


def pointwise_tiles(weight: np.ndarray) -> np.ndarray:
    """weight [Cout, Cin] -> tiles [coutTiles, cinTiles, 16(k=cin), 16(n=cout)]"""
    cout, cin = weight.shape
    co_p, ci_p = _pad16(cout), _pad16(cin)
    padded = np.zeros((co_p, ci_p), dtype=np.float32)
    padded[:cout, :cin] = weight
    tiles = padded.reshape(co_p // TILE, TILE, ci_p // TILE, TILE)   # [coT, n, ciT, k]
    return tiles.transpose(0, 2, 3, 1)                               # [coT, ciT, k, n]


def export(net: M.FogUNet, out_prefix: Path) -> dict:
    writer = BlobWriter()
    layers = []
    for name, layer in net.layers():
        cin = layer.depthwise.in_channels
        cout = layer.pointwise.out_channels
        dw_w = layer.depthwise.weight.detach().cpu().numpy().reshape(cin, 9)
        dw_b = layer.depthwise.bias.detach().cpu().numpy()
        pw_w = layer.pointwise.weight.detach().cpu().numpy().reshape(cout, cin)
        pw_b = np.zeros(_pad16(cout), np.float32)
        pw_b[:cout] = layer.pointwise.bias.detach().cpu().numpy()
        entry = {"name": name, "type": "dsconv", "cin": cin, "cout": cout, "cin_padded": _pad16(cin), "cout_padded": _pad16(cout),
                 "cin_tiles": _pad16(cin) // TILE, "cout_tiles": _pad16(cout) // TILE}
        entry["dw_weight"] = writer.add(dw_w)
        entry["dw_bias"] = writer.add(dw_b)
        entry["pw_weight"] = writer.add(pointwise_tiles(pw_w))
        entry["pw_bias"] = writer.add(pw_b)
        layers.append(entry)
    head_w = net.head.weight.detach().cpu().numpy().reshape(16, 16)
    head = {"name": "head", "type": "pointwise", "cin": 16, "cout": 16, "cin_padded": 16, "cout_padded": 16, "cin_tiles": 1, "cout_tiles": 1}
    head["pw_weight"] = writer.add(pointwise_tiles(head_w))
    head["pw_bias"] = writer.add(net.head.bias.detach().cpu().numpy())
    layers.append(head)
    blob = writer.blob()

    manifest = {
        "format": "fog_unet_fp16_v1",
        "dtype": "float16", "endianness": "little", "offset_units": "halves", "section_alignment_halves": ALIGN,
        "total_halves": int(blob.size),
        "tile": {"M": 16, "N": 16, "K": 16, "weights_operand": "B", "B_shape": "[K = input channels][N = output channels]",
                 "layout": "row-major", "stride": 16, "tile_order": "(coutTile, cinTile), cinTile fastest",
                 "element": "tile[k][n] = W[coutTile*16 + n][cinTile*16 + k]"},
        "depthwise": {"layout": "[C][9], k = ky*3 + kx", "padding": "replicate (clamp-to-edge)"},
        "graph": [
            "e1 = DS(e1)(input)                       @ h",
            "e2 = DS(e2)(avgpool2(e1))                @ h/2",
            "e3 = DS(e3)(avgpool2(e2))                @ h/4",
            "d3 = DS(d3)(e3)                          @ h/4",
            "d2 = DS(d2)(nearest_up2(d3)) + e2        @ h/2",
            "d1 = DS(d1)(nearest_up2(d2)) + e1        @ h",
            "head = PW(head)(d1)                      @ h (no activation)",
            "DS(x) = leaky_relu(pointwise(depthwise3x3(x) + dw_bias) + pw_bias, slope)",
        ],
        "leaky_relu_slope": M.LEAKY_SLOPE,
        "input_channels": {"0-2": "log1p(noisy_rgb * exposure / light_intensity)", "3": "linear_depth / far", "4-5": "half-res motion (px) * motion_scale",
                           "6-8": "log1p(warped_history_rgb)", "9": "disocclusion mask (1 = invalid)", "10-13": "warped hidden state", "14-15": "zero"},
        "head_channels": {"0-8": "3x3 kernel logits -> softmax", "9": "alpha -> sigmoid, max(alpha, mask)", "10-13": "hidden -> tanh", "14-15": "unused"},
        "constants": {"radiance_exposure": D.RADIANCE_EXPOSURE, "far": D.FAR_PLANE, "motion_scale": D.MOTION_INPUT_SCALE,
                      "disocclusion_threshold": D.DISOCCLUSION_THRESHOLD, "upsample_depth_sigma": M.UPSAMPLE_DEPTH_SIGMA},
        "layers": layers,
    }
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    blob.astype("<f2").tofile(str(out_prefix) + ".bin")
    Path(str(out_prefix) + ".json").write_text(json.dumps(manifest, indent=1))
    # flat text twin of the manifest for the C++ loader (PoFogNet.cpp): one layer per line
    lines = ["# fog_unet_fp16_v1 total_halves=%d" % blob.size, "# name type cin cout cin_tiles cout_tiles dw_weight dw_bias pw_weight pw_bias (offsets in halves, -1 = none)"]
    for l in layers:
        lines.append(" ".join(str(v) for v in (l["name"], l["type"], l["cin"], l["cout"], l["cin_tiles"], l["cout_tiles"],
                                                l.get("dw_weight", -1), l.get("dw_bias", -1), l["pw_weight"], l["pw_bias"])))
    Path(str(out_prefix) + ".layers.txt").write_text("\n".join(lines) + "\n")
    return manifest


# -------------------------------------------------------------------------------------------------
# numpy reference forward: consumes ONLY the blob + manifest
# -------------------------------------------------------------------------------------------------
def np_forward(blob: np.ndarray, manifest: dict, x: np.ndarray, act_dtype=np.float32) -> np.ndarray:
    """x [C,h,w] -> head [16,h,w]. act_dtype=float16 rounds every stored activation to fp16 like the shader."""
    slope = manifest["leaky_relu_slope"]
    layers = {l["name"]: l for l in manifest["layers"]}
    W = blob.astype(np.float32)

    def depthwise(t, layer):
        c = layer["cin"]
        w = W[layer["dw_weight"]:layer["dw_weight"] + c * 9].reshape(c, 9)
        b = W[layer["dw_bias"]:layer["dw_bias"] + c]
        p = np.pad(t, ((0, 0), (1, 1), (1, 1)), mode="edge")
        h, wd = t.shape[1:]
        out = np.zeros_like(t)
        for ky in range(3):
            for kx in range(3):
                out += w[:, ky * 3 + kx, None, None] * p[:, ky:ky + h, kx:kx + wd]
        return out + b[:, None, None]

    def pointwise(t, layer):
        ci_t, co_t = layer["cin_tiles"], layer["cout_tiles"]
        h, wd = t.shape[1:]
        a = np.zeros((ci_t * TILE, h * wd), np.float32)
        a[:t.shape[0]] = t.reshape(t.shape[0], -1)
        pixels = a.T                                    # [px, Cin]  (A operand rows = pixels)
        out = np.zeros((h * wd, co_t * TILE), np.float32)
        for co in range(co_t):
            for ci in range(ci_t):
                off = layer["pw_weight"] + (co * ci_t + ci) * TILE * TILE
                tile = W[off:off + TILE * TILE].reshape(TILE, TILE)     # [k][n], row-major
                out[:, co * TILE:(co + 1) * TILE] += pixels[:, ci * TILE:(ci + 1) * TILE] @ tile
        out += W[layer["pw_bias"]:layer["pw_bias"] + co_t * TILE]
        return out.T.reshape(co_t * TILE, h, wd)[:layer["cout"]]

    def ds(t, name):
        y = pointwise(depthwise(t, layers[name]).astype(act_dtype).astype(np.float32), layers[name])
        y = np.where(y >= 0, y, slope * y)
        return y.astype(act_dtype).astype(np.float32)

    def pool(t):
        c, h, w = t.shape
        return t.reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))

    def up(t):
        return t.repeat(2, axis=1).repeat(2, axis=2)

    x = x.astype(act_dtype).astype(np.float32)
    e1 = ds(x, "e1")
    e2 = ds(pool(e1), "e2")
    e3 = ds(pool(e2), "e3")
    d3 = ds(e3, "d3")
    d2 = (ds(up(d3), "d2") + e2).astype(act_dtype).astype(np.float32)
    d1 = (ds(up(d2), "d1") + e1).astype(act_dtype).astype(np.float32)
    return pointwise(d1, layers["head"])


def verify(net: M.FogUNet, blob: np.ndarray, manifest: dict, data_root: str | None) -> dict:
    """Compare the numpy blob forward against PyTorch on a real network input (first frame of the first
    captured sequence, with a second frame so the history/mask channels are populated)."""
    torch.manual_seed(0)
    if data_root:
        seq = D.load_sequence(D.sequence_dirs(data_root)[0])  # first sequence only (a full capture does not fit in RAM)
        frames = D.full_frames(seq, "cpu")
        state = M.RecurrentState()
        x = None
        net_cpu = net.cpu().eval()
        with torch.no_grad():
            for t in range(2):
                frame = {k: v[t] for k, v in frames.items() if k != "reference"}
                noisy, depth_half = frame["noisy"], frame["depth_half"]
                motion_half = D.half_res_motion(frame["motion"], frame["depth"])
                n, _, h, w = noisy.shape
                prev_h = state.history if state.history is not None else torch.zeros(n, 4, h, w)
                prev_s = state.hidden if state.hidden is not None else torch.zeros(n, 4, h, w)
                (wh, ws), mask = D.reproject(motion_half, depth_half, state.depth_half, [prev_h, prev_s])
                x = M.build_input(noisy, depth_half, motion_half, wh, mask, ws)
                _, _, state, _ = M.denoise_step(net_cpu, frame, state)
        x = x[:, :, :128, :128]   # crop keeps the numpy reference fast
    else:
        x = torch.randn(1, 16, 64, 64)

    # PyTorch reference with the SAME fp16-rounded weights (isolates the blob/layout from quantisation)
    quantised = M.FogUNet()
    quantised.load_state_dict({k: v.half().float() for k, v in net.state_dict().items()})
    with torch.no_grad():
        ref_q = quantised.eval()(x)[0].numpy()
        ref_full = net.cpu().eval()(x)[0].numpy()
    out32 = np_forward(blob, manifest, x[0].numpy(), np.float32)
    out16 = np_forward(blob, manifest, x[0].numpy(), np.float16)
    scale = max(1e-6, float(np.abs(ref_q).max()))
    report = {
        "input_shape": list(x.shape),
        "head_abs_max": scale,
        "blob_vs_torch_same_fp16_weights_max_abs": float(np.abs(out32 - ref_q).max()),
        "fp16_weight_quantisation_max_abs": float(np.abs(ref_q - ref_full).max()),
        "fp16_activations_vs_fp32_max_abs": float(np.abs(out16 - ref_q).max()),
    }
    report["pass"] = report["blob_vs_torch_same_fp16_weights_max_abs"] < 1e-4 * max(1.0, scale) and \
        report["fp16_activations_vs_fp32_max_abs"] < 2e-2 * max(1.0, scale)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="training/checkpoints/smoke/latest.pt")
    parser.add_argument("--out", default="training/export/fog_unet")
    parser.add_argument("--data", default="data/pilot2", help="capture used for the verification input")
    args = parser.parse_args()
    net = M.FogUNet()
    state = torch.load(args.checkpoint, map_location="cpu")
    net.load_state_dict(state["model"])
    manifest = export(net, Path(args.out))
    blob = np.fromfile(args.out + ".bin", dtype="<f2")
    print(f"wrote {args.out}.bin ({blob.size} halves, {blob.size * 2} bytes) and {args.out}.json ({len(manifest['layers'])} layers)")
    report = verify(net, blob, manifest, args.data if Path(args.data).exists() else None)
    print(json.dumps(report, indent=1))
    Path(args.out + "_verify.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
