"""Dataset + reprojection for the neural volumetric fog denoiser.

Captured data (PoVulkan capture mode, see PoVulkan/PoFogCapture.h) per frame, float16:
    noisy       [H/2, W/2, 4]  1-spp in-scatter rgb + transmittance (8 jittered steps)
    depth       [H,   W]       linear view depth (far plane for sky)
    depth_half  [H/2, W/2]     linear depth of the nearest surface in each 2x2 block
    motion      [H,   W,   2]  current UV - previous UV (valid everywhere, incl. sky)
    reference   [H,   W,   4]  converged in-scatter rgb + transmittance (128 spp, 128 steps)

Conventions shared with the shaders
-----------------------------------
* Images are NCHW tensors. UV origin is the top-left pixel corner, pixel (x, y) has centre
  ((x + 0.5) / W, (y + 0.5) / H) - the same as Vulkan texture coordinates.
* Radiance normalisation: rgb_n = rgb / lightIntensity * RADIANCE_EXPOSURE (light.intensity in
  params.json; the shader has it in LightParams.colorIntensity.a). Dividing by the intensity removes the
  per-sequence light scale; the fixed exposure (8) brings typical in-scatter into ~0.1-1 so the log
  tonemap below is meaningful. Transmittance is already in [0, 1] and is not scaled.
* Network-facing tonemap: tm(x) = log1p(x) on normalised rgb (losses and network inputs). Kernel
  filtering and temporal blending happen on *linear* normalised radiance, so the filter stays
  energy conserving; only the loss and the input features are tonemapped.
* Motion is stored (after loading) in HALF-RES PIXELS: motion_uv * (W/2, H/2). This keeps it valid for
  random crops. Half-res motion = the full-res motion of the texel that provided the nearest depth in
  each 2x2 block (the same texel the fog pass marched to).

Pass 2 (depth-aware temporal reprojection), mirrored exactly by `reproject()`:
    prevUV        = uv - motion_px / (w, h)        (motion in half-res pixels, (w, h) = half-res size)
    warped(X)     = bilinear(X_prev, prevUV), clamp-to-edge  (grid_sample, align_corners=False, border)
    prevWarpedZ   = bilinear(depth_half_prev, prevUV)
    disoccluded   = prevUV outside [0,1]^2  OR  |z - prevWarpedZ| > threshold * z   (or no history)
    history, hidden = warped(...) * (1 - disoccluded)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DISOCCLUSION_THRESHOLD = 0.05   # relative depth difference
RADIANCE_EXPOSURE = 8.0         # see 'Radiance normalisation'
FAR_PLANE = 10.0                # matches PoVulkan (params.json "far")
MOTION_INPUT_SCALE = 1.0 / 16.0 # half-res pixels -> network input units
MOTION_LIMIT_PX = 64.0          # larger or non-finite motion = camera cut (see sanitize_motion)


def tonemap(x: torch.Tensor) -> torch.Tensor:
    """log1p tonemap for normalised radiance (rgb) used by losses / metrics / inputs."""
    return torch.log1p(torch.clamp(x, min=0.0))


# -------------------------------------------------------------------------------------------------
# reprojection (Pass 2)
# -------------------------------------------------------------------------------------------------
def pixel_uv(height: int, width: int, device) -> torch.Tensor:
    """[1, 2, H, W] pixel-centre UVs."""
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=0)[None]


def bilinear_sample(image: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Sample `image` [N,C,h,w] at UVs [N,2,H,W] like a Vulkan linear/clamp-to-edge sampler."""
    grid = (uv * 2.0 - 1.0).permute(0, 2, 3, 1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def reproject(motion_half_px: torch.Tensor, depth_half: torch.Tensor, prev_depth_half: torch.Tensor | None,
              prev_buffers: list[torch.Tensor | None], threshold: float = DISOCCLUSION_THRESHOLD):
    """Pass 2. motion_half_px [N,2,h,w] (current-minus-previous, half-res pixels), depths [N,1,h,w] linear.
    prev_buffers: previous-frame half-res buffers (history rgba, hidden...) or None.
    Returns (warped buffers zeroed where disoccluded, disocclusion mask [N,1,h,w] with 1 = invalid)."""
    n, _, h, w = depth_half.shape
    if prev_depth_half is None:
        mask = torch.ones_like(depth_half)
        return [torch.zeros_like(b) if b is not None else None for b in prev_buffers], mask
    motion_half_px, bad_motion = sanitize_motion(motion_half_px)
    uv = pixel_uv(h, w, depth_half.device).expand(n, -1, -1, -1)
    scale = torch.tensor([w, h], device=depth_half.device, dtype=torch.float32).view(1, 2, 1, 1)
    prev_uv = uv - motion_half_px / scale
    outside = ((prev_uv < 0.0) | (prev_uv > 1.0)).any(dim=1, keepdim=True)
    prev_z = bilinear_sample(prev_depth_half, prev_uv)
    depth_reject = torch.abs(depth_half - prev_z) > threshold * depth_half
    samples = [bilinear_sample(b, prev_uv) if b is not None else None for b in prev_buffers]
    finite = torch.isfinite(prev_z)
    for s in samples:
        if s is not None:
            finite &= torch.isfinite(s).all(dim=1, keepdim=True)
    invalid = outside | depth_reject | bad_motion | ~finite
    # where, not a multiply by (1 - mask): NaN * 0 is NaN (same as fog_reproject.slang)
    warped = [torch.where(invalid, torch.zeros_like(s), s) if s is not None else None for s in samples]
    return warped, invalid.to(depth_half.dtype)


def sanitize_motion(motion_half_px: torch.Tensor):
    """Non-finite or > MOTION_LIMIT_PX motion (a point behind the previous camera, e.g. after a camera cut)
    -> zero motion, flagged so the pixel counts as disoccluded. Never triggers on the captured training data
    (|motion| <= ~20 half-res px). Returns (motion, bad [N,1,h,w] bool)."""
    bad = (~torch.isfinite(motion_half_px) | (motion_half_px.abs() > MOTION_LIMIT_PX)).any(dim=1, keepdim=True)
    return torch.where(bad, torch.zeros_like(motion_half_px), motion_half_px), bad


def half_res_motion(motion: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """motion [N,2,H,W], depth [N,1,H,W] -> [N,2,H/2,W/2] motion of the nearest-depth texel per 2x2."""
    n, _, hgt, wid = depth.shape
    d = depth.reshape(n, 1, hgt // 2, 2, wid // 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(n, 1, hgt // 2, wid // 2, 4)
    m = motion.reshape(n, 2, hgt // 2, 2, wid // 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(n, 2, hgt // 2, wid // 2, 4)
    idx = d.argmin(dim=-1, keepdim=True)
    return torch.gather(m, -1, idx.expand(-1, 2, -1, -1, -1)).squeeze(-1)


# -------------------------------------------------------------------------------------------------
# dataset
# -------------------------------------------------------------------------------------------------
@dataclass
class Sequence:
    name: str
    intensity: float
    noisy: torch.Tensor       # [T,4,h,w] normalised
    depth: torch.Tensor       # [T,1,H,W] linear
    depth_half: torch.Tensor  # [T,1,h,w]
    motion: torch.Tensor      # [T,2,H,W] half-res pixels
    reference: torch.Tensor   # [T,4,H,W] normalised


def _normalise_rgba(a: np.ndarray, intensity: float) -> torch.Tensor:
    t = torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1)
    t[:3] *= RADIANCE_EXPOSURE / intensity
    return t.half()


def load_sequence(seq_dir: Path) -> Sequence:
    params = json.loads((seq_dir / "params.json").read_text())
    intensity = float(params["light"]["intensity"])
    frames = [f["frame"] for f in params["frames"]]

    def load(frame: int, name: str) -> np.ndarray:
        return np.load(seq_dir / f"f{frame:04d}_{name}.npy")

    noisy = torch.stack([_normalise_rgba(load(f, "noisy"), intensity) for f in frames])
    reference = torch.stack([_normalise_rgba(load(f, "reference"), intensity) for f in frames])
    depth = torch.stack([torch.from_numpy(load(f, "depth"))[None] for f in frames])
    depth_half = torch.stack([torch.from_numpy(load(f, "depth_half"))[None] for f in frames])
    half_w, half_h = params["half_resolution"]
    to_px = torch.tensor([half_w, half_h], dtype=torch.float32).view(2, 1, 1)
    motion = torch.stack([(torch.from_numpy(load(f, "motion")).float().permute(2, 0, 1) * to_px).half() for f in frames])
    return Sequence(seq_dir.name, intensity, noisy, depth, depth_half, motion, reference)


def sequence_dirs(root: str | Path, names: list[str] | None = None) -> list[Path]:
    root = Path(root)
    dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "params.json").exists()]
    return [p for p in dirs if p.name in names] if names else dirs


def load_capture(root: str | Path, names: list[str] | None = None) -> list[Sequence]:
    """Loads whole sequences into memory (fp16). `names` filters before loading."""
    return [load_sequence(p) for p in sequence_dirs(root, names)]


class LazySequence:
    """A sequence left on disk: crops are read through numpy memory maps, so captures larger than RAM
    can be trained on (the full 200 x 16 720p capture is ~46 GB as fp16). Same normalisation as
    load_sequence."""

    def __init__(self, seq_dir: Path):
        params = json.loads((seq_dir / "params.json").read_text())
        self.dir = seq_dir
        self.name = seq_dir.name
        self.intensity = float(params["light"]["intensity"])
        self.frames = [f["frame"] for f in params["frames"]]
        half_w, half_h = params["half_resolution"]
        self.half_size = (half_h, half_w)
        self.to_px = np.array([half_w, half_h], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.frames)

    def _read(self, frame: int, name: str, ys: slice, xs: slice) -> np.ndarray:
        a = np.load(self.dir / f"f{frame:04d}_{name}.npy", mmap_mode="r")
        return np.array(a[ys, xs], dtype=np.float32)

    def crop(self, t0: int, window: int, y: int, x: int, ch: int) -> dict[str, torch.Tensor]:
        """Half-res crop (y, x, ch) of frames t0..t0+window, each [window, C, h, w] float32."""
        hs, ws = slice(y, y + ch), slice(x, x + ch)
        fs, fx = slice(2 * y, 2 * (y + ch)), slice(2 * x, 2 * (x + ch))
        scale = RADIANCE_EXPOSURE / self.intensity
        out = {k: [] for k in ("noisy", "depth", "depth_half", "motion", "reference")}
        for f in self.frames[t0:t0 + window]:
            noisy = self._read(f, "noisy", hs, ws)
            noisy[..., :3] *= scale
            reference = self._read(f, "reference", fs, fx)
            reference[..., :3] *= scale
            out["noisy"].append(noisy.transpose(2, 0, 1))
            out["reference"].append(reference.transpose(2, 0, 1))
            out["depth"].append(self._read(f, "depth", fs, fx)[None])
            out["depth_half"].append(self._read(f, "depth_half", hs, ws)[None])
            out["motion"].append((self._read(f, "motion", fs, fx) * self.to_px).transpose(2, 0, 1))
        # match the eager path, which stores everything as fp16
        return {k: torch.from_numpy(np.stack(v)).half() for k, v in out.items()}


def lazy_capture(root: str | Path, names: list[str] | None = None) -> list[LazySequence]:
    return [LazySequence(p) for p in sequence_dirs(root, names)]


class SequenceCrops:
    """Random unrolled windows + spatial crops from in-memory sequences (crops kept 4-aligned in
    half-res so the U-Net's two 2x2 poolings divide exactly)."""

    def __init__(self, sequences: list[Sequence], window: int, crop_half: int, seed: int = 0):
        self.sequences = sequences
        self.window = window
        self.crop_half = crop_half
        self.rng = np.random.default_rng(seed)

    def sample(self, batch: int, device) -> dict[str, torch.Tensor]:
        out = {k: [] for k in ("noisy", "depth", "depth_half", "motion", "reference")}
        for _ in range(batch):
            s = self.sequences[self.rng.integers(len(self.sequences))]
            lazy = isinstance(s, LazySequence)
            t_count = len(s) if lazy else s.noisy.shape[0]
            t0 = int(self.rng.integers(0, t_count - self.window + 1))
            h, w = s.half_size if lazy else s.noisy.shape[-2:]
            ch = self.crop_half
            y = int(self.rng.integers(0, (h - ch) // 4 + 1)) * 4
            x = int(self.rng.integers(0, (w - ch) // 4 + 1)) * 4
            if lazy:
                for k, v in s.crop(t0, self.window, y, x, ch).items():
                    out[k].append(v)
                continue
            sl = slice(t0, t0 + self.window)
            out["noisy"].append(s.noisy[sl, :, y:y + ch, x:x + ch])
            out["depth_half"].append(s.depth_half[sl, :, y:y + ch, x:x + ch])
            out["depth"].append(s.depth[sl, :, 2 * y:2 * (y + ch), 2 * x:2 * (x + ch)])
            out["motion"].append(s.motion[sl, :, 2 * y:2 * (y + ch), 2 * x:2 * (x + ch)])
            out["reference"].append(s.reference[sl, :, 2 * y:2 * (y + ch), 2 * x:2 * (x + ch)])
        # -> [T, N, C, H, W] float32 on device
        return {k: torch.stack(v, dim=1).to(device=device, dtype=torch.float32) for k, v in out.items()}


def full_frames(seq: Sequence, device) -> dict[str, torch.Tensor]:
    """Whole sequence as a batch of one: [T, 1, C, H, W]."""
    return {k: getattr(seq, k)[:, None].to(device=device, dtype=torch.float32)
            for k in ("noisy", "depth", "depth_half", "motion", "reference")}
