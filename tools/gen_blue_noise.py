"""Generate a tileable single-channel blue-noise texture with the void-and-cluster method.

Ulichney, "The void-and-cluster method for dither array generation", SPIE 1993.

Usage:
    python tools/gen_blue_noise.py [--size 128] [--sigma 1.5] [--seed 7] [--out PoVulkan/textures/blue_noise_128.png]

The output is an 8-bit greyscale PNG whose values are the void-and-cluster ranks scaled to
0..255. It tiles seamlessly (all energy computations are toroidal). The fog ray marcher samples it
per pixel and adds a per-frame golden-ratio (R1) offset to decorrelate frames.
"""
import argparse

import numpy as np
from PIL import Image


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    d = np.minimum(np.arange(size), size - np.arange(size)).astype(np.float64)  # toroidal distance
    g = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2.0 * sigma * sigma))
    return g


def add_energy(energy: np.ndarray, kernel: np.ndarray, y: int, x: int, sign: float) -> None:
    energy += sign * np.roll(np.roll(kernel, y, axis=0), x, axis=1)


def void_and_cluster(size: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = size * size
    kernel = gaussian_kernel(size, sigma)

    # --- initial binary pattern: ~10% ones, relaxed by swapping tightest cluster -> largest void
    ones = max(1, n // 10)
    pattern = np.zeros((size, size), dtype=bool)
    pattern.flat[rng.choice(n, ones, replace=False)] = True
    energy = np.real(np.fft.ifft2(np.fft.fft2(pattern.astype(np.float64)) * np.fft.fft2(kernel)))
    while True:
        cluster = np.argmax(np.where(pattern, energy, -np.inf))
        cy, cx = divmod(int(cluster), size)
        pattern[cy, cx] = False
        add_energy(energy, kernel, cy, cx, -1.0)
        void = np.argmin(np.where(pattern, np.inf, energy))
        vy, vx = divmod(int(void), size)
        if (vy, vx) == (cy, cx):
            pattern[cy, cx] = True
            add_energy(energy, kernel, cy, cx, 1.0)
            break
        pattern[vy, vx] = True
        add_energy(energy, kernel, vy, vx, 1.0)

    ranks = np.zeros((size, size), dtype=np.int64)
    prototype = pattern.copy()
    proto_energy = energy.copy()

    # --- phase 1: remove tightest clusters from the prototype, ranks ones-1 .. 0
    work = prototype.copy()
    work_energy = proto_energy.copy()
    for rank in range(ones - 1, -1, -1):
        cluster = np.argmax(np.where(work, work_energy, -np.inf))
        cy, cx = divmod(int(cluster), size)
        work[cy, cx] = False
        add_energy(work_energy, kernel, cy, cx, -1.0)
        ranks[cy, cx] = rank

    # --- phases 2+3: fill largest voids, ranks ones .. n-1
    # (phase 3's "tightest cluster of zeros" is the same pixel as the largest void of ones,
    #  because the zeros' energy is const - ones' energy for a normalised toroidal kernel)
    work = prototype.copy()
    work_energy = proto_energy.copy()
    for rank in range(ones, n):
        void = np.argmin(np.where(work, np.inf, work_energy))
        vy, vx = divmod(int(void), size)
        work[vy, vx] = True
        add_energy(work_energy, kernel, vy, vx, 1.0)
        ranks[vy, vx] = rank

    return ranks


def radial_low_frequency_ratio(values: np.ndarray) -> float:
    """Fraction of (non-DC) spectral power in the lowest 1/8 of frequencies; ~0.05 for white noise
    of this size, much lower for good blue noise."""
    v = values - values.mean()
    p = np.abs(np.fft.fftshift(np.fft.fft2(v))) ** 2
    size = v.shape[0]
    yy, xx = np.mgrid[:size, :size] - size // 2
    r = np.sqrt(xx ** 2 + yy ** 2)
    low = (r > 0) & (r < size / 16)
    return float(p[low].sum() / p[r > 0].sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--sigma", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="PoVulkan/textures/blue_noise_128.png")
    args = parser.parse_args()

    ranks = void_and_cluster(args.size, args.sigma, args.seed)
    n = args.size * args.size
    assert np.array_equal(np.sort(ranks.ravel()), np.arange(n)), "ranks must be a permutation"
    img = (ranks * 256 // n).astype(np.uint8)
    Image.fromarray(img, mode="L").save(args.out)

    white = np.random.default_rng(1).random((args.size, args.size))
    print(f"wrote {args.out}: {args.size}x{args.size}, histogram flat={np.all(np.bincount(img.ravel(), minlength=256) == n // 256)}")
    print(f"low-frequency power ratio: blue={radial_low_frequency_ratio(img.astype(np.float64)):.4f} "
          f"white={radial_low_frequency_ratio(white):.4f}")


if __name__ == "__main__":
    main()
