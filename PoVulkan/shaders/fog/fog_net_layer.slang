// Pass 3: one layer of the recurrent KPCN U-Net (see training/model.py), one dispatch per layer.
//
//   y = LeakyReLU( pointwise1x1( depthwise3x3( resample(src) ) + dwBias ) + pwBias )  [+ skip]
//
// resample: same resolution, 2x2 average pool, or 2x nearest upsample (depthwise padding = clamp to
// the destination tensor's edge, i.e. PyTorch padding_mode="replicate" after pool/upsample).
// The head layer runs with no depthwise, no activation, no skip.
//
// Two variants from this source (compile-time define):
//   USE_COOPMAT=1  pointwise 1x1 on cooperative matrices: A = 16 pixels x 16 input channels from
//                  groupshared (row-major, stride Cin), B = 16x16 weight tile from the blob (row-major,
//                  stride 16, [cin][cout]), fp32 accumulator. Requires VK_KHR_cooperative_matrix with a
//                  16x16x16 subgroup-scope fp16 -> fp32 entry.
//   USE_COOPMAT=0  scalar fp16 path (weights cached in groupshared, fp32 accumulation) for GPUs
//                  without cooperative matrices (MX550, Iris Xe).
//
// Compiled offline: fog_net_layer_{scalar,coopmat}_c{16,32,64}.cs.spv (entry csLayer)
//
// Workgroup: 16 x 4 output pixels, 64 threads. Dispatch (ceil(W/16), ceil(H/4), 1) at the destination level.
//   * Each row of the tile is 16 consecutive pixels, so a 16-pixel x 16-channel block of an NHWC tensor is
//     one row-major matrix with stride C (LAYOUT.md). The coop-matrix path therefore runs its whole epilogue
//     on the accumulator: bias preloaded into it, LeakyReLU per element, fp16 conversion, skip tile added as a
//     matrix, stored straight to the destination. No groupshared accumulator.
//   * Depthwise 3x3: the resampled (pooled / upsampled / same) input for the 18 x 6 halo is staged in
//     groupshared 16 channels at a time, so each source texel is fetched once per tile instead of once per tap.
// Padding columns (W <= x < Wp) are computed and written like real pixels (the buffers are Wp wide; nothing
// reads them); rows y >= H are skipped.
// MAXC (16/32/64) sizes groupshared per variant; the host picks the smallest variant >= max(Cin, Cout).
// Feature tensors: half, NHWC, padded width (LAYOUT.md). Weight blob: training/export.py layout.
//
// Set 0:
//   0  STORAGE_BUFFER  src activations (half, NHWC, Cin)
//   1  STORAGE_BUFFER  dst activations (half, NHWC, Cout)
//   2  STORAGE_BUFFER  skip activations (half, NHWC, Cout) - bound to dst when unused
//   3  STORAGE_BUFFER  weight blob (half)

#ifndef USE_COOPMAT
#define USE_COOPMAT 0
#endif
#ifndef MAXC
#define MAXC 64
#endif
// FUSE_TAIL=1: the "tail" pass = layer d1 + head (1x1, 16 -> 16) + KPCN reconstruction in one dispatch
// (fog_net_tail_{coopmat,scalar}.cs.spv, MAXC = 32). d1's output and the head stay in groupshared; the head is
// written to the head buffer only when FLAG_WRITE_HEAD is set (replay dumps). Extra bindings 4-9, see below.
#ifndef FUSE_TAIL
#define FUSE_TAIL 0
#endif

import fog_net_common;
#if FUSE_TAIL
import fog_common;
#endif
#if USE_COOPMAT
using namespace linalg;
#endif

struct LayerParams
{
    uint srcW, srcH, srcWp;
    uint dstW, dstH, dstWp;
    uint skipWp;
    uint cin, cout, cinTiles, coutTiles;
    uint dwWeight, dwBias, pwWeight, pwBias;   // offsets into the blob (halves)
    uint flags;                                // bits 0-1 resample (0 same, 1 pool, 2 up), bit 2 depthwise, bit 3 LeakyReLU, bit 4 skip add,
                                               // bit 5 (tail) write the head buffer
    uint headPwWeight, headPwBias;             // tail: head layer offsets into the blob (halves)
    uint pad0, pad1;
};
[[vk::push_constant]] ConstantBuffer<LayerParams> pc;

// The same NHWC half buffers viewed 4 channels at a time (Cin, Cout are multiples of 16) ...
[[vk::binding(0, 0)]] RWStructuredBuffer<vector<half, 4>> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<vector<half, 4>> dst;
[[vk::binding(2, 0)]] RWStructuredBuffer<vector<half, 4>> skip;
[[vk::binding(3, 0)]] StructuredBuffer<half> weights;
#if USE_COOPMAT
// ... and one half at a time for the cooperative-matrix loads / stores (aliases of bindings 1 and 2)
[[vk::binding(1, 0)]] RWStructuredBuffer<half> dstHalf;
[[vk::binding(2, 0)]] RWStructuredBuffer<half> skipHalf;
#endif

#if USE_COOPMAT
#ifndef COOP_TILE_H
#define COOP_TILE_H 8
#endif
#define TILE_W_ 16                            // a tile row = one 16-pixel matrix row block
#define TILE_H_ COOP_TILE_H
#else
#define TILE_W_ 8                             // the scalar path has no row constraint; 8 x 8 has the smaller halo
#define TILE_H_ 8
#endif
static const uint TILE_W = TILE_W_;
static const uint TILE_H = TILE_H_;
static const uint PIXELS = TILE_W * TILE_H;   // one thread per pixel
static const uint HALO_W = TILE_W + 2;
static const uint HALO_H = TILE_H + 2;
static const uint HALO = HALO_W * HALO_H;     // 108
static const uint CHUNK4 = 4;                 // depthwise channel chunk: 4 x 4 = 16 channels

static const uint FLAG_DEPTHWISE = 4u;
static const uint FLAG_ACTIVATION = 8u;
static const uint FLAG_SKIP = 16u;
static const uint FLAG_WRITE_HEAD = 32u;

#if FUSE_TAIL
// Tail-only bindings (KPCN, see fog_kpcn.slang): binding 1 (dst) is the head buffer.
[[vk::binding(4, 0)]] RWStructuredBuffer<vector<half, 4>> netInput;   // X, disocclusion mask in channel 9
[[vk::binding(5, 0)]] Sampler2D noisy;                                 // half-res 1-spp fog (point)
[[vk::binding(6, 0)]] Sampler2D warpedHistory;                         // Pass 2 output (point)
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> historyOut;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hiddenOut;
[[vk::binding(9, 0)]] ConstantBuffer<LightParams> light;
groupshared half sD1[PIXELS * 16];                 // d1 output tile, row = pixel, 16 channels
groupshared half sHead[PIXELS * 16];               // head output tile
#endif

groupshared half sA[PIXELS * MAXC];               // depthwise output = pointwise A operand, row = pixel, stride Cin
groupshared vector<half, 4> sHalo[HALO * CHUNK4]; // resampled input for the 18 x 6 halo, 16 channels
groupshared vector<half, 4> sDw[(MAXC / 4) * 10]; // depthwise weights [c4][9] then biases [c4] (fp16 math, see step 2)
#if USE_COOPMAT
groupshared float sBias[16 * MAXC];               // pointwise bias replicated on 16 rows (accumulator init)
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
typealias MatH = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#else
groupshared float4 sBias4[MAXC / 4];              // pointwise bias
groupshared vector<half, 4> sW[MAXC * MAXC / 4];  // pointwise weights [cin][cout/4]
#endif

uint nhwc4(uint x, uint y, uint c4, uint paddedWidth, uint channels)
{
    return (y * paddedWidth + x) * (channels / 4u) + c4;
}

// Resampled input (4 channels) at destination-level coordinates, clamped to the destination tensor.
vector<half, 4> fetch_input(int2 p, uint c4)
{
    p = clamp(p, int2(0), int2(pc.dstW, pc.dstH) - 1);
    uint mode = pc.flags & 3u;
    if (mode == 1u)
    {
        uint2 s = uint2(p) * 2u;
        float4 sum = float4(src[nhwc4(s.x, s.y, c4, pc.srcWp, pc.cin)]) + float4(src[nhwc4(s.x + 1, s.y, c4, pc.srcWp, pc.cin)]) +
                     float4(src[nhwc4(s.x, s.y + 1, c4, pc.srcWp, pc.cin)]) + float4(src[nhwc4(s.x + 1, s.y + 1, c4, pc.srcWp, pc.cin)]);
        return vector<half, 4>(sum * 0.25);  // the pooled tensor is fp16 in the AMP-trained network
    }
    uint2 s = mode == 2u ? uint2(p) / 2u : uint2(p);
    return src[nhwc4(s.x, s.y, c4, pc.srcWp, pc.cin)];
}

#if FUSE_TAIL
// KPCN reconstruction for one half-res pixel, identical to fog_kpcn.slang (MODE_NEURAL) except that the head
// comes from groupshared (row `pix` of sHead).
float4 noisy_normalised(int2 p, float normalise)
{
    p = clamp(p, int2(0), int2(pc.dstW, pc.dstH) - 1);
    float4 v = noisy.Load(int3(p, 0));
    return float4(v.rgb * normalise, v.a);
}

void kpcn(int2 p, uint pix)
{
    if (p.x >= int(pc.dstW) || p.y >= int(pc.dstH))
    {
        return;
    }
    float normalise = RADIANCE_EXPOSURE / max(light.colorIntensity.a, 1e-6);
    float mask = float(netInput[nhwc4(uint(p.x), uint(p.y), 2u, pc.dstWp, NET_CHANNELS)].y);   // channel 9
    float4 history = warpedHistory.Load(int3(p, 0));
    float h[16];
    [ForceUnroll]
    for (uint c = 0; c < 16; ++c)
    {
        h[c] = float(sHead[pix * 16u + c]);
    }
    float maxLogit = h[0];
    [ForceUnroll]
    for (uint k = 1; k < 9; ++k)
    {
        maxLogit = max(maxLogit, h[k]);
    }
    float weightSum = 0.0;
    float4 filtered = float4(0.0);
    [ForceUnroll]
    for (uint k = 0; k < 9; ++k)
    {
        float w = exp(h[k] - maxLogit);
        weightSum += w;
        filtered += w * noisy_normalised(p + int2(int(k % 3u) - 1, int(k / 3u) - 1), normalise);
    }
    filtered /= weightSum;
    float alpha = max(1.0 / (1.0 + exp(-h[9])), mask);
    historyOut[p] = alpha * filtered + (1.0 - alpha) * history;
    hiddenOut[p] = float4(tanh(h[10]), tanh(h[11]), tanh(h[12]), tanh(h[13]));
}
#endif

[shader("compute")]
[numthreads(TILE_W_ * TILE_H_, 1, 1)]
void csLayer(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    uint t = threadId.x;
    int2 origin = int2(groupId.xy) * int2(TILE_W, TILE_H);
    uint cin = pc.cin;
    uint cout = pc.cout;
    uint cin4 = cin / 4u;
    uint cout4 = cout / 4u;
    bool depthwise = (pc.flags & FLAG_DEPTHWISE) != 0u;

    // ---- 1. parameters -> groupshared
    if (depthwise)
    {
        for (uint i = t; i < cin4 * 10u; i += PIXELS)
        {
            uint base = i < cin4 * 9u ? pc.dwWeight + (i / 9u) * 36u + (i % 9u) : pc.dwBias + (i - cin4 * 9u) * 4u;
            uint stride = i < cin4 * 9u ? 9u : 1u;   // [C][9] layout: 4 consecutive channels are 9 halves apart
            sDw[i] = vector<half, 4>(weights[base], weights[base + stride], weights[base + 2u * stride], weights[base + 3u * stride]);
        }
    }
#if USE_COOPMAT
    for (uint i = t; i < 16u * cout; i += PIXELS)
    {
        sBias[i] = float(weights[pc.pwBias + (i & (cout - 1u))]);
    }
#else
    uint cout4Shift = firstbithigh(cout4);
    for (uint i = t; i < cout4; i += PIXELS)
    {
        uint b = pc.pwBias + i * 4u;
        sBias4[i] = float4(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
    // [cin][cout/4] from the 16x16 B tiles (tile row = cin, column = cout)
    for (uint i = t; i < cin * cout4; i += PIXELS)
    {
        uint ci = i >> cout4Shift;
        uint co = (i & (cout4 - 1u)) * 4u;
        uint b = pc.pwWeight + ((co >> 4u) * pc.cinTiles + (ci >> 4u)) * 256u + (ci & 15u) * 16u + (co & 15u);
        sW[i] = vector<half, 4>(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
#endif

    // ---- 2. depthwise 3x3 (+ bias) from the groupshared halo, or a plain copy for the head -> sA
    // Work items are (pixel, 4-channel group) with the channel group fastest across lanes, so lanes write
    // contiguous halves of sA (row = pixel) and read contiguous entries of sHalo ([halo pixel][group]).
    if (depthwise)
    {
        for (uint chunk = 0; chunk < cin4; chunk += CHUNK4)
        {
            GroupMemoryBarrierWithGroupSync();   // parameters ready / previous chunk's halo consumed
            for (uint i = t; i < HALO * CHUNK4; i += PIXELS)
            {
                uint h = i / CHUNK4;
                int2 p = origin + int2(int(h % HALO_W), int(h / HALO_W)) - 1;
                sHalo[i] = fetch_input(p, chunk + (i % CHUNK4));
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint i = t; i < PIXELS * CHUNK4; i += PIXELS)
            {
                uint pix = i / CHUNK4;
                uint q = i % CHUNK4;
                uint c4 = chunk + q;
                uint h0 = (pix / TILE_W) * HALO_W + pix % TILE_W;
                // fp16 arithmetic (packed half2 FMAs, no conversions): 9 taps + bias, like the fp16 autocast conv
                vector<half, 4> r = sDw[cin4 * 9u + c4];
                [ForceUnroll]
                for (uint k = 0; k < 9; ++k)
                {
                    r += sDw[c4 * 9u + k] * sHalo[(h0 + (k / 3u) * HALO_W + k % 3u) * CHUNK4 + q];
                }
                uint a = pix * cin + c4 * 4u;
                sA[a] = r.x; sA[a + 1u] = r.y; sA[a + 2u] = r.z; sA[a + 3u] = r.w;
            }
        }
    }
    else
    {
        uint cin4Shift = firstbithigh(cin4);
        for (uint i = t; i < PIXELS * cin4; i += PIXELS)
        {
            uint pix = i >> cin4Shift;
            uint c4 = i & (cin4 - 1u);
            vector<half, 4> r = fetch_input(origin + int2(int(pix % TILE_W), int(pix / TILE_W)), c4);
            uint a = pix * cin + c4 * 4u;
            sA[a] = r.x; sA[a + 1u] = r.y; sA[a + 2u] = r.z; sA[a + 3u] = r.w;
        }
    }
    GroupMemoryBarrierWithGroupSync();

#if USE_COOPMAT
    // ---- 3. pointwise 1x1 + epilogue on cooperative matrices, one 16-pixel row x 16 output channels per tile
    uint lanes = WaveGetLaneCount();
    uint subgroups = max(PIXELS / lanes, 1u);
    uint subgroupId = t / lanes;
    uint tiles = TILE_H * pc.coutTiles;
    for (uint tileIndex = subgroupId; tileIndex < tiles; tileIndex += subgroups)
    {
        uint row = tileIndex / pc.coutTiles;
        uint colTile = tileIndex - row * pc.coutTiles;
        uint y = uint(origin.y) + row;
        if (y >= pc.dstH)
        {
            continue;   // uniform per subgroup
        }
        MatC acc = MatC.Load<CoopMatMatrixLayout.RowMajor>(sBias, colTile * 16u, cout);
        for (uint k = 0; k < pc.cinTiles; ++k)
        {
            MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(sA, row * 16u * cin + k * 16u, cin);
            MatB b = MatB.Load<CoopMatMatrixLayout.RowMajor>(weights, pc.pwWeight + (colTile * pc.cinTiles + k) * 256u, 16u);
            acc = coopMatMulAdd<float, false>(a, b, acc);
        }
        if ((pc.flags & FLAG_ACTIVATION) != 0u)
        {
            for (uint e = 0; e < acc.GetLength(); ++e)
            {
                float x = acc[e];
                acc[e] = x >= 0.0 ? x : LEAKY_SLOPE * x;
            }
        }
        MatH result = MatH(acc);
        if ((pc.flags & FLAG_SKIP) != 0u)
        {
            result = result + MatH.Load<CoopMatMatrixLayout.RowMajor>(skipHalf, (y * pc.skipWp + uint(origin.x)) * cout + colTile * 16u, cout);
        }
#if FUSE_TAIL
        result.Store<CoopMatMatrixLayout.RowMajor>(sD1, row * 256u, 16u);   // d1: cout = 16, colTile = 0
#else
        result.Store<CoopMatMatrixLayout.RowMajor>(dstHalf, (y * pc.dstWp + uint(origin.x)) * cout + colTile * 16u, cout);
#endif
    }
#if FUSE_TAIL
    // ---- 4. head 1x1 (16 -> 16, bias, no activation) on the d1 tile
    GroupMemoryBarrierWithGroupSync();   // sD1 complete, sBias free
    for (uint i = t; i < 256u; i += PIXELS)
    {
        sBias[i] = float(weights[pc.headPwBias + (i & 15u)]);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint row = subgroupId; row < TILE_H; row += subgroups)
    {
        MatC acc = MatC.Load<CoopMatMatrixLayout.RowMajor>(sBias, 0, 16u);
        MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(sD1, row * 256u, 16u);
        MatB b = MatB.Load<CoopMatMatrixLayout.RowMajor>(weights, pc.headPwWeight, 16u);
        acc = coopMatMulAdd<float, false>(a, b, acc);
        MatH h = MatH(acc);
        h.Store<CoopMatMatrixLayout.RowMajor>(sHead, row * 256u, 16u);
        uint y = uint(origin.y) + row;
        if ((pc.flags & FLAG_WRITE_HEAD) != 0u && y < pc.dstH)
        {
            h.Store<CoopMatMatrixLayout.RowMajor>(dstHalf, (y * pc.dstWp + uint(origin.x)) * 16u, 16u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    kpcn(origin + int2(int(t % TILE_W), int(t / TILE_W)), t);
#endif
#else
    // ---- 3. scalar 1x1 dot products, bias, LeakyReLU, skip add, store    (items: pixel x 4 output channels)
    for (uint i = t; i < PIXELS * cout4; i += PIXELS)
    {
        uint pix = i >> cout4Shift;
        uint co4 = i & (cout4 - 1u);
        int2 p = origin + int2(int(pix % TILE_W), int(pix / TILE_W));
        if (p.y >= int(pc.dstH))
        {
            continue;
        }
        float4 v = sBias4[co4];
        uint aBase = pix * cin;
        for (uint ci = 0; ci < cin; ++ci)
        {
            v += float(sA[aBase + ci]) * float4(sW[(ci << cout4Shift) + co4]);
        }
        if ((pc.flags & FLAG_ACTIVATION) != 0u)
        {
            v = select(v >= 0.0, v, LEAKY_SLOPE * v);
        }
        if ((pc.flags & FLAG_SKIP) != 0u)
        {
            v = float4(vector<half, 4>(v)) + float4(skip[nhwc4(uint(p.x), uint(p.y), co4, pc.skipWp, cout)]);
        }
#if FUSE_TAIL
        vector<half, 4> r = vector<half, 4>(v);     // d1: cout = 16
        uint d = pix * 16u + co4 * 4u;
        sD1[d] = r.x; sD1[d + 1u] = r.y; sD1[d + 2u] = r.z; sD1[d + 3u] = r.w;
#else
        dst[nhwc4(uint(p.x), uint(p.y), co4, pc.dstWp, cout)] = vector<half, 4>(v);
#endif
    }
#if FUSE_TAIL
    // ---- 4. head 1x1 (16 -> 16, bias, no activation) on the d1 tile
    GroupMemoryBarrierWithGroupSync();   // sD1 complete, sW / sBias4 free
    for (uint i = t; i < 64u; i += PIXELS)
    {
        uint ci = i >> 2u;
        uint co = (i & 3u) * 4u;
        uint b = pc.headPwWeight + ci * 16u + co;   // single 16x16 tile, row = cin
        sW[i] = vector<half, 4>(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
    for (uint i = t; i < 4u; i += PIXELS)
    {
        uint b = pc.headPwBias + i * 4u;
        sBias4[i] = float4(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = t; i < PIXELS * 4u; i += PIXELS)
    {
        uint pix = i >> 2u;
        uint co4 = i & 3u;
        float4 v = sBias4[co4];
        for (uint ci = 0; ci < 16u; ++ci)
        {
            v += float(sD1[pix * 16u + ci]) * float4(sW[ci * 4u + co4]);
        }
        vector<half, 4> r = vector<half, 4>(v);
        uint d = pix * 16u + co4 * 4u;
        sHead[d] = r.x; sHead[d + 1u] = r.y; sHead[d + 2u] = r.z; sHead[d + 3u] = r.w;
        int2 p = origin + int2(int(pix % TILE_W), int(pix / TILE_W));
        if ((pc.flags & FLAG_WRITE_HEAD) != 0u && p.y < int(pc.dstH))
        {
            dst[nhwc4(uint(p.x), uint(p.y), co4, pc.dstWp, 16u)] = r;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    kpcn(origin + int2(int(t % TILE_W), int(t / TILE_W)), t);
#endif
#endif
}
