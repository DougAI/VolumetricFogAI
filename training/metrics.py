"""Image metrics for the fog denoiser (all on tonemapped rgb, log1p(rgb / lightIntensity)).

PSNR uses a peak of 1.0 in tonemapped units (normalised radiance e^1 - 1 ~ 1.7). SSIM is the usual
11x11 Gaussian (sigma 1.5) SSIM averaged over channels, computed with the same peak. FLIP (NVIDIA
"FLIP: A Difference Evaluator for Alternating Images", Andersson et al. 2020) is used when the
`flip_evaluator` package is installed (pip install flip-evaluator); otherwise it is reported as n/a.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dataset import tonemap


def psnr(output: torch.Tensor, reference: torch.Tensor) -> float:
    mse = torch.mean((tonemap(output[:, :3]) - tonemap(reference[:, :3])) ** 2).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _gaussian(window: int = 11, sigma: float = 1.5, device=None):
    x = torch.arange(window, device=device, dtype=torch.float32) - window // 2
    g = torch.exp(-x ** 2 / (2 * sigma * sigma))
    g = g / g.sum()
    return g


def ssim(output: torch.Tensor, reference: torch.Tensor) -> float:
    # float64: blur(a*a) - mu^2 cancels catastrophically in reduced precision. On CUDA, cuDNN may pick a TF32
    # convolution for some memory layouts (e.g. tensors permuted from HWC numpy arrays), which pushed SSIM above 1.
    a = tonemap(output[:, :3]).double().contiguous()
    b = tonemap(reference[:, :3]).double().contiguous()
    c = a.shape[1]
    g = _gaussian(device=a.device).double()
    kx = g.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = g.view(1, 1, -1, 1).repeat(c, 1, 1, 1)

    def blur(t):
        return F.conv2d(F.conv2d(t, kx, groups=c), ky, groups=c)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = blur(a), blur(b)
    sa = blur(a * a) - mu_a ** 2
    sb = blur(b * b) - mu_b ** 2
    sab = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    return s.mean().item()


def flip(output: torch.Tensor, reference: torch.Tensor):
    try:
        import flip_evaluator  # type: ignore
    except ImportError:
        return None
    a = torch.clamp(tonemap(output[0, :3]), 0, 1).permute(1, 2, 0).cpu().numpy()
    b = torch.clamp(tonemap(reference[0, :3]), 0, 1).permute(1, 2, 0).cpu().numpy()
    _, mean_error, _ = flip_evaluator.evaluate(b, a, "LDR")
    return float(mean_error)


def temporal_error(outputs: list[torch.Tensor], references: list[torch.Tensor]) -> float:
    """Mean |(o_t - o_{t-1}) - (r_t - r_{t-1})| in tonemapped units (flicker relative to the reference)."""
    errs = []
    for t in range(1, len(outputs)):
        do = tonemap(outputs[t][:, :3]) - tonemap(outputs[t - 1][:, :3])
        dr = tonemap(references[t][:, :3]) - tonemap(references[t - 1][:, :3])
        errs.append(torch.mean(torch.abs(do - dr)).item())
    return sum(errs) / max(1, len(errs))


def evaluate_sequence(outputs: list[torch.Tensor], references: list[torch.Tensor]) -> dict:
    p = [psnr(o, r) for o, r in zip(outputs, references)]
    s = [ssim(o, r) for o, r in zip(outputs, references)]
    f = [flip(o, r) for o, r in zip(outputs, references)]
    return {
        "psnr": sum(p) / len(p),
        "ssim": sum(s) / len(s),
        "flip": (sum(f) / len(f)) if all(v is not None for v in f) else None,
        "temporal": temporal_error(outputs, references),
    }
