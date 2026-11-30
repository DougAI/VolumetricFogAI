# Neural fog: tensor layouts, weight tiling and the PyTorch ↔ Slang channel map

This file is the contract between `training/` (PyTorch) and the Slang passes in this folder.

## Resolutions

| level | size (1080p internal) | size (720p internal) | tensors |
|---|---|---|---|
| full | 1920 × 1080 | 1280 × 720 | scene depth, motion, reference, final image |
| L0 = half | 960 × 540 | 640 × 360 | noisy fog, X, e1, d1, head, history, hidden |
| L1 = half / 2 | 480 × 270 | 320 × 180 | e2, d2 |
| L2 = half / 4 | 240 × 135 | 160 × 90 | e3, d3 |

The internal resolution is rounded down to a multiple of 8, so the half-resolution input divides exactly by
the two 2 × 2 poolings.

## Feature tensors (activations)

The activations are `RWStructuredBuffer<half>` buffers in NHWC order. Pixels are stored one after another, and
each pixel's channels are contiguous with channel stride 1.

```
index(x, y, c) = (y * Wp + x) * C + c        Wp = round_up(W, 16),  C ∈ {16, 32, 64}
```

* A row of 16 consecutive pixels × 16 consecutive channels is a row-major 16 × 16 block with stride C.
  That is the A operand of a cooperative-matrix load (`MatA.Load<RowMajor>(buf, index(x0, y, c0), C)`).
  The layer shader stages its A tiles in groupshared memory using the same row = pixel, stride = C layout.
* The shaders read and write 4 channels at a time by viewing the same buffers as
  `RWStructuredBuffer<vector<half, 4>>`. The element index is `index(x, y, c) / 4`.
* Padding pixels (`x ≥ W`) are never read or written.

| buffer | level | C | producer |
|---|---|---|---|
| X | L0 | 16 | fog_reproject (Pass 2) |
| e1 | L0 | 16 | layer e1 |
| e2 | L1 | 32 | layer e2 (2 × 2 average pool of e1) |
| e3 | L2 | 64 | layer e3 (pool of e2) |
| d3 | L2 | 64 | layer d3 |
| d2 | L1 | 32 | layer d2 (2× nearest upsample of d3) + e2 |
| d1 | L0 | 16 | layer d1 (upsample of d2) + e1 |
| head | L0 | 16 | layer head (1 × 1 only, no activation) |

## Input channels (X): `model.build_input` ↔ `fog_reproject.slang`

| ch | content | normalisation |
|---|---|---|
| 0-2 | noisy in-scattered rgb | `log1p(rgb * 8 / lightIntensity)` |
| 3 | linear depth of the nearest texel in each 2 × 2 footprint | `/ far (10)` |
| 4-5 | motion of that texel, current − previous, in half-res pixels | `/ 16` |
| 6-8 | warped history rgb (already normalised) | `log1p` |
| 9 | disocclusion mask (1 = history invalid) | — |
| 10-13 | warped previous hidden state | — (tanh range) |
| 14-15 | zero padding | — |

## Head channels: `model.decode_head` ↔ `fog_kpcn.slang`

| ch | content | activation |
|---|---|---|
| 0-8 | 3 × 3 kernel; k = ky·3 + kx is the tap at offset (kx − 1, ky − 1) | softmax |
| 9 | temporal blend α | sigmoid, then `max(α, mask)` |
| 10-13 | new hidden state | tanh |
| 14-15 | unused | — |

## Weight blob (`training/export/fog_unet.bin`, `.json`, `.layers.txt`)

The blob is a single array of little-endian fp16 values. All offsets are in halves, and every section starts
on a multiple of 256 halves (512 bytes).

Per depthwise-separable layer (e1, e2, e3, d3, d2, d1):

| section | layout |
|---|---|
| `dw_weight` | `[Cin][9]`, k = ky·3 + kx |
| `dw_bias` | `[Cin]` |
| `pw_weight` | 16 × 16 tiles, see below |
| `pw_bias` | `[Cout]` |

The head layer has only `pw_weight` and `pw_bias` (16 → 16).

### Pointwise (1 × 1) tiles: the cooperative-matrix B operand

`Out[16 px][Cout] = A[16 px][Cin] × B[Cin][Cout]`, where `B = Wᵀ` (PyTorch's pointwise weight is `[Cout][Cin]`).

```
tile_offset(coT, ciT) = pw_weight + (coT * cinTiles + ciT) * 256          (cinTile varies fastest)
tile[k][n]            = W[coT*16 + n][ciT*16 + k]                         (row = input ch, col = output ch)
```

Each tile is row-major with stride 16, so
`MatB.Load<CoopMatMatrixLayout.RowMajor>(weights, tile_offset, 16)` reads B with no runtime transposition.
For output tile `coT`, the result is the sum over `ciT` of `A(ciT) × B(coT, ciT)`. The accumulator is fp32
(16 × 16 × 16 fp16 → fp32, chosen from `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`). The scalar path
unpacks the same tiles into a groupshared `[Cin][Cout]` matrix.

## Layer dispatch (`fog_net_layer.slang`)

* Each workgroup has one thread per output pixel at the destination level:
  * Cooperative-matrix path: 16 × 8 pixels (128 threads, `COOP_TILE_H` = host `gk_coop_tile_h`),
    `(ceil(W/16), ceil(H/8), 1)` groups. Each tile row is 16 consecutive
    pixels, so a 16-pixel × 16-channel block of an NHWC tensor is one row-major matrix with stride C. The epilogue
    runs on the accumulator: it starts from the bias, applies LeakyReLU per element, converts to fp16, adds the
    skip tile and stores the tile straight to the destination buffer.
  * Scalar path: 8 × 8 pixels, `(ceil(W/8), ceil(H/8), 1)` groups.
  * Padding columns (`W ≤ x < Wp`) are computed and written like real pixels and never read. Rows `y ≥ H` are skipped.
* The depthwise input (pooled, upsampled or same-resolution) is staged once per tile in groupshared memory for
  the 1-pixel halo, 16 channels at a time. Each source texel is resampled once per tile, not once per tap.
  The 9 taps + bias accumulate in fp16 (packed half FMAs); the pointwise accumulator is fp32.
* Fused tail (`FUSE_TAIL=1`, `fog_net_tail_*.cs.spv`): layer d1, the head (1 × 1, 16 → 16) and the KPCN
  reconstruction run in one dispatch at d1's tiling. d1's output and the head stay in groupshared. The head
  buffer is written only for replay dumps. `PO_FOG_UNFUSED=1` runs d1, head and `fog_kpcn.slang` separately.
* `y = LeakyReLU_0.1(pointwise(depthwise3x3(resample(src)) + dwBias) + pwBias) [+ skip]`.
  * Depthwise padding is clamp-to-edge on the resampled tensor, equivalent to PyTorch `padding_mode="replicate"`.
  * The skip is added after the activation, matching `model.py`.
* Variants:
  * `USE_COOPMAT = 0|1`.
  * `MAXC = 16|32|64` sizes the groupshared arrays. The host picks the smallest variant ≥ max(Cin, Cout).
* The host places a synchronization2 memory barrier (compute write → compute read/write) between every pair
  of dispatches.

## Reconstruction (`fog_kpcn.slang`, `fog_composite.slang`)

* The KPCN pass applies the 3 × 3 kernel to the normalised noisy rgb and transmittance, with clamp-to-edge.
  It then blends with the warped history using α. The result is the half-res `history[cur]` in normalised
  units, and it becomes next frame's history.
* The composite applies the joint bilateral 2× upsample from `model.bilateral_upsample`: bilinear weights ×
  `exp(−|z_full − z_half| / (0.05 · z_full))`, falling back to bilinear when the total weight is < 1e-4. It
  then de-normalises (`× intensity / 8`) and composites `scene · T + inscatter`.
