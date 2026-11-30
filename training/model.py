"""Recurrent KPCN U-Net for the neural volumetric fog denoiser / upscaler.

Network (runs at HALF resolution, all channel counts are multiples of 16 for 16x16 cooperative
matrix tiles):

    input  16 ch  ->  e1 = DS(16->16)            @ h      (encoder stage 1)
                      e2 = DS(16->32)(pool(e1))  @ h/2    (encoder stage 2)
                      e3 = DS(32->64)(pool(e2))  @ h/4    (encoder stage 3)
                      d3 = DS(64->64)(e3)        @ h/4    (decoder stage 3 / bottleneck)
                      d2 = DS(64->32)(up(d3)) + e2  @ h/2 (decoder stage 2)
                      d1 = DS(32->16)(up(d2)) + e1  @ h   (decoder stage 1)
                      head = PW(16->16)(d1)       @ h     (no activation)

    DS(cin->cout) = depthwise 3x3 (+bias) -> pointwise 1x1 (+bias) -> LeakyReLU(0.1)
    pool = 2x2 average, up = 2x nearest.
    Skips are ADDED (not concatenated) so every tensor stays at 16/32/64 channels; concatenation would
    create 48/96-channel tensors and extra pointwise work for the same receptive field.

Input channels (16):
    0-2   noisy in-scatter rgb, tonemapped log1p(rgb / lightIntensity)
    3     linear depth / far
    4-5   half-res motion (half-res pixels) * 1/16
    6-8   warped history rgb, tonemapped
    9     disocclusion mask (1 = history invalid)
    10-13 warped previous hidden state (4 ch). The brief reserves 6 zero-padding channels; four of
          them carry the recurrent state so the state re-enters the network without growing the
          input past one 16-wide tile.
    14-15 zero padding

Head channels (16):
    0-8   3x3 filter kernel logits -> softmax
    9     temporal blend alpha -> sigmoid (forced to 1 where the history is disoccluded)
    10-13 new hidden state -> tanh
    14-15 unused (padding)

Reconstruction (all on linear, intensity-normalised radiance; transmittance filtered with rgb):
    filtered = sum_k w_k * noisy_rgbaT(neighbour k)                  (3x3 KPCN, clamp-to-edge)
    blended  = alpha * filtered + (1 - alpha) * warped_history_rgbaT (half res, becomes next history)
    output   = joint-bilateral 2x upsample of `blended` guided by full-res depth
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import FAR_PLANE, MOTION_INPUT_SCALE, reproject, sanitize_motion, tonemap, half_res_motion

LEAKY_SLOPE = 0.1
UPSAMPLE_DEPTH_SIGMA = 0.05   # relative depth tolerance of the bilateral upsample
HIDDEN_CHANNELS = 4


class DSConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.depthwise = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=True, padding_mode="replicate")
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=True)

    def forward(self, x):
        return F.leaky_relu(self.pointwise(self.depthwise(x)), LEAKY_SLOPE)


class FogUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = DSConv(16, 16)
        self.e2 = DSConv(16, 32)
        self.e3 = DSConv(32, 64)
        self.d3 = DSConv(64, 64)
        self.d2 = DSConv(64, 32)
        self.d1 = DSConv(32, 16)
        self.head = nn.Conv2d(16, 16, 1, bias=True)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        d3 = self.d3(e3)
        d2 = self.d2(F.interpolate(d3, scale_factor=2, mode="nearest")) + e2
        d1 = self.d1(F.interpolate(d2, scale_factor=2, mode="nearest")) + e1
        return self.head(d1)

    # ordered list used by the exporter (name, module)
    def layers(self):
        return [("e1", self.e1), ("e2", self.e2), ("e3", self.e3), ("d3", self.d3), ("d2", self.d2), ("d1", self.d1)]


# -------------------------------------------------------------------------------------------------
# reconstruction ops (mirrored by the Slang shaders)
# -------------------------------------------------------------------------------------------------
def apply_kernel3x3(image: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """image [N,C,h,w], weights [N,9,h,w] (k = ky*3 + kx, ky/kx in 0..2 for offsets -1..1)."""
    n, c, h, w = image.shape
    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
    out = torch.zeros_like(image)
    for ky in range(3):
        for kx in range(3):
            out = out + weights[:, ky * 3 + kx:ky * 3 + kx + 1] * padded[:, :, ky:ky + h, kx:kx + w]
    return out


def bilateral_upsample(half: torch.Tensor, depth_half: torch.Tensor, depth_full: torch.Tensor,
                       sigma: float = UPSAMPLE_DEPTH_SIGMA) -> torch.Tensor:
    """Joint bilateral 2x upsample: each full-res pixel blends its 4 nearest half-res texels with
    bilinear weights * exp(-|z_full - z_half| / (sigma * z_full)). Falls back to plain bilinear when
    all four weights vanish."""
    n, c, h, w = half.shape
    H, W = depth_full.shape[-2:]
    # full-res pixel centre in half-res texel coordinates
    fy = (torch.arange(H, device=half.device, dtype=torch.float32) + 0.5) / 2.0 - 0.5
    fx = (torch.arange(W, device=half.device, dtype=torch.float32) + 0.5) / 2.0 - 0.5
    y0 = torch.floor(fy).clamp(0, h - 1).long(); y1 = (y0 + 1).clamp(max=h - 1)
    x0 = torch.floor(fx).clamp(0, w - 1).long(); x1 = (x0 + 1).clamp(max=w - 1)
    ty = (fy - torch.floor(fy)).clamp(0, 1); tx = (fx - torch.floor(fx)).clamp(0, 1)
    # border rows/cols: floor(-0.25) = -1 -> clamp gives y0 = 0 with t = 0.75; force full weight on texel 0
    ty = torch.where(fy < 0, torch.zeros_like(ty), ty); tx = torch.where(fx < 0, torch.zeros_like(tx), tx)

    def gather(t, yi, xi):
        return t[:, :, yi][:, :, :, xi]

    acc = torch.zeros(n, c, H, W, device=half.device, dtype=half.dtype)
    wsum = torch.zeros(n, 1, H, W, device=half.device, dtype=half.dtype)
    bil = torch.zeros(n, c, H, W, device=half.device, dtype=half.dtype)
    for yi, wy in ((y0, 1 - ty), (y1, ty)):
        for xi, wx in ((x0, 1 - tx), (x1, tx)):
            wb = (wy[:, None] * wx[None, :])[None, None]
            zh = gather(depth_half, yi, xi)
            wd = torch.exp(-torch.abs(depth_full - zh) / (sigma * depth_full + 1e-6))
            wt = wb * wd
            val = gather(half, yi, xi)
            acc = acc + wt * val
            wsum = wsum + wt
            bil = bil + wb * val
    return torch.where(wsum > 1e-4, acc / wsum.clamp(min=1e-4), bil)


def build_input(noisy, depth_half, motion_half, warped_history, mask, warped_hidden):
    """All [N,C,h,w] half-res tensors -> [N,16,h,w] network input (see module docstring)."""
    n, _, h, w = noisy.shape
    pad = torch.zeros(n, 2, h, w, device=noisy.device, dtype=noisy.dtype)
    return torch.cat([
        tonemap(noisy[:, :3]),
        depth_half / FAR_PLANE,
        motion_half * MOTION_INPUT_SCALE,
        tonemap(warped_history[:, :3]),
        mask,
        warped_hidden,
        pad,
    ], dim=1)


def decode_head(head: torch.Tensor, mask: torch.Tensor):
    kernel = torch.softmax(head[:, 0:9], dim=1)
    alpha = torch.sigmoid(head[:, 9:10])
    alpha = torch.maximum(alpha, mask)   # no valid history -> use the filtered current frame only
    hidden = torch.tanh(head[:, 10:14])
    return kernel, alpha, hidden


class RecurrentState:
    def __init__(self):
        self.history = None      # [N,4,h,w] half-res blended rgbaT
        self.hidden = None       # [N,4,h,w]
        self.depth_half = None   # [N,1,h,w]


def denoise_step(net: FogUNet, frame: dict, state: RecurrentState):
    """One frame. frame: noisy [N,4,h,w], depth [N,1,H,W], depth_half [N,1,h,w], motion [N,2,H,W]
    (half-res pixels). Returns (full-res output [N,4,H,W], half-res blended, new state, aux)."""
    noisy, depth_half = frame["noisy"], frame["depth_half"]
    n, _, h, w = noisy.shape
    motion_half, _ = sanitize_motion(half_res_motion(frame["motion"], frame["depth"]))   # network input motion (Pass 2)
    prev_history = state.history if state.history is not None else torch.zeros(n, 4, h, w, device=noisy.device)
    prev_hidden = state.hidden if state.hidden is not None else torch.zeros(n, HIDDEN_CHANNELS, h, w, device=noisy.device)
    (warped_history, warped_hidden), mask = reproject(motion_half, depth_half, state.depth_half, [prev_history, prev_hidden])
    x = build_input(noisy, depth_half, motion_half, warped_history, mask, warped_hidden)
    head = net(x)
    kernel, alpha, hidden = decode_head(head.float(), mask)
    filtered = apply_kernel3x3(noisy, kernel)
    blended = alpha * filtered + (1.0 - alpha) * warped_history
    output = bilateral_upsample(blended, depth_half, frame["depth"])
    new_state = RecurrentState()
    new_state.history, new_state.hidden, new_state.depth_half = blended, hidden, depth_half
    return output, blended, new_state, {"alpha": alpha, "mask": mask}
