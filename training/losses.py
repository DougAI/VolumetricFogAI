"""Losses for the fog denoiser.

Both terms are computed on the tonemapped output: rgb -> log1p(rgb / lightIntensity) (see
dataset.tonemap), transmittance (channel 3) as-is. The log tonemap keeps bright forward-scattering
views (normalised radiance ~1) from dominating thin fog (~0.01).

    spatial  = L1(tm(out_t), tm(ref_t))
    temporal = L1((tm(out_t) - tm(out_{t-1})) - (tm(ref_t) - tm(ref_{t-1})))   (frame-to-frame change
               must match the reference's change: penalises flicker without blurring real motion)
    total    = w_spatial * spatial + w_temporal * temporal
"""
from __future__ import annotations

import torch

from dataset import tonemap


def tonemap_rgba(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([tonemap(x[:, :3]), x[:, 3:4]], dim=1)


class FogLoss:
    def __init__(self, w_spatial: float = 1.0, w_temporal: float = 0.5):
        self.w_spatial = w_spatial
        self.w_temporal = w_temporal

    def __call__(self, outputs: list[torch.Tensor], references: list[torch.Tensor]):
        spatial = torch.zeros((), device=outputs[0].device)
        temporal = torch.zeros((), device=outputs[0].device)
        prev_o = prev_r = None
        for o, r in zip(outputs, references):
            to, tr = tonemap_rgba(o), tonemap_rgba(r)
            spatial = spatial + torch.mean(torch.abs(to - tr))
            if prev_o is not None:
                temporal = temporal + torch.mean(torch.abs((to - prev_o) - (tr - prev_r)))
            prev_o, prev_r = to, tr
        spatial = spatial / len(outputs)
        temporal = temporal / max(1, len(outputs) - 1)
        total = self.w_spatial * spatial + self.w_temporal * temporal
        return total, {"spatial": spatial.detach(), "temporal": temporal.detach()}
