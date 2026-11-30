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
//                  stride 16, [cin][cout]), accumulator float (or half with ACC_HALF=1). Requires
//                  VK_KHR_cooperative_matrix with a 16x16x16 subgroup-scope fp16 entry.
//   USE_COOPMAT=0  scalar fp16 path (weights cached in groupshared, fp32 accumulation) for GPUs
//                  without cooperative matrices (MX550, Iris Xe).
//
// Compiled offline: fog_net_layer_scalar.cs.spv, fog_net_layer_coopmat.cs.spv (entry csLayer)
//
// Workgroup: 8x8 output pixels, 64 threads. Dispatch (ceil(W/8), ceil(H/8), 1) at the destination level.
// Memory: activations are read as half4 (4 channels) straight from the NHWC buffers (the 3x3 taps hit L1);
// groupshared holds only the depthwise result (A operand), the 1x1 weights (scalar path) or the
// accumulators (coop-matrix path), keeping occupancy high. Each thread produces 4 output channels.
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
#ifndef ACC_HALF
#define ACC_HALF 0
#endif
#ifndef MAXC
#define MAXC 64
#endif

import fog_net_common;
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
    uint flags;                                // bits 0-1 resample (0 same, 1 pool, 2 up), bit 2 depthwise, bit 3 LeakyReLU, bit 4 skip add
};
[[vk::push_constant]] ConstantBuffer<LayerParams> pc;

// The same NHWC half buffers viewed 4 channels at a time (Cin, Cout are multiples of 16).
[[vk::binding(0, 0)]] RWStructuredBuffer<vector<half, 4>> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<vector<half, 4>> dst;
[[vk::binding(2, 0)]] RWStructuredBuffer<vector<half, 4>> skip;
[[vk::binding(3, 0)]] StructuredBuffer<half> weights;

static const uint TILE = 8;
static const uint PIXELS = 64;

static const uint FLAG_DEPTHWISE = 4u;
static const uint FLAG_ACTIVATION = 8u;
static const uint FLAG_SKIP = 16u;

groupshared half sA[PIXELS * MAXC];          // depthwise output = pointwise A operand, row = pixel, stride Cin
groupshared float4 sDw[(MAXC / 4) * 10];     // depthwise weights [c4][9] then biases [c4]
groupshared float4 sBias[MAXC / 4];          // pointwise bias
#if USE_COOPMAT
#if ACC_HALF
typealias AccT = half;
#else
typealias AccT = float;
#endif
groupshared AccT sC[PIXELS * MAXC];          // pointwise result, row = pixel, stride Cout
typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatC = CoopMat<AccT, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
#else
groupshared vector<half, 4> sW[MAXC * MAXC / 4]; // pointwise weights [cin][cout/4]
#endif

uint nhwc4(uint x, uint y, uint c4, uint paddedWidth, uint channels)
{
    return (y * paddedWidth + x) * (channels / 4u) + c4;
}

// Resampled input (4 channels) at destination-level coordinates, clamped to the destination tensor.
float4 fetch_input(int2 p, uint c4)
{
    p = clamp(p, int2(0), int2(pc.dstW, pc.dstH) - 1);
    uint mode = pc.flags & 3u;
    if (mode == 1u)
    {
        uint2 s = uint2(p) * 2u;
        float4 sum = float4(src[nhwc4(s.x, s.y, c4, pc.srcWp, pc.cin)]) + float4(src[nhwc4(s.x + 1, s.y, c4, pc.srcWp, pc.cin)]) +
                     float4(src[nhwc4(s.x, s.y + 1, c4, pc.srcWp, pc.cin)]) + float4(src[nhwc4(s.x + 1, s.y + 1, c4, pc.srcWp, pc.cin)]);
        return float4(vector<half, 4>(sum * 0.25));  // the pooled tensor is fp16 in the AMP-trained network
    }
    uint2 s = mode == 2u ? uint2(p) / 2u : uint2(p);
    return float4(src[nhwc4(s.x, s.y, c4, pc.srcWp, pc.cin)]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csLayer(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    uint t = threadId.x;
    int2 origin = int2(groupId.xy) * int(TILE);
    uint cin = pc.cin;
    uint cout = pc.cout;
    uint cin4 = cin / 4u;
    uint cout4 = cout / 4u;
    uint cin4Shift = firstbithigh(cin4);
    uint cout4Shift = firstbithigh(cout4);
    bool depthwise = (pc.flags & FLAG_DEPTHWISE) != 0u;

    // ---- 1. parameters -> groupshared
    if (depthwise)
    {
        for (uint i = t; i < cin4 * 10u; i += PIXELS)
        {
            uint base = i < cin4 * 9u ? pc.dwWeight + (i / 9u) * 36u + (i % 9u) : pc.dwBias + (i - cin4 * 9u) * 4u;
            uint stride = i < cin4 * 9u ? 9u : 1u;   // [C][9] layout: 4 consecutive channels are 9 halves apart
            sDw[i] = float4(weights[base], weights[base + stride], weights[base + 2u * stride], weights[base + 3u * stride]);
        }
    }
    for (uint i = t; i < cout4; i += PIXELS)
    {
        uint b = pc.pwBias + i * 4u;
        sBias[i] = float4(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
#if !USE_COOPMAT
    // [cin][cout/4] from the 16x16 B tiles (tile row = cin, column = cout)
    for (uint i = t; i < cin * cout4; i += PIXELS)
    {
        uint ci = i >> cout4Shift;
        uint co = (i & (cout4 - 1u)) * 4u;
        uint b = pc.pwWeight + ((co >> 4u) * pc.cinTiles + (ci >> 4u)) * 256u + (ci & 15u) * 16u + (co & 15u);
        sW[i] = vector<half, 4>(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]);
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    // ---- 2. depthwise 3x3 (+ bias), or a plain copy for the head -> sA     (items: pixel x 4-channel group)
    for (uint i = t; i < PIXELS * cin4; i += PIXELS)
    {
        uint pix = i >> cin4Shift;
        uint c4 = i & (cin4 - 1u);
        int2 p = origin + int2(int(pix % TILE), int(pix / TILE));
        float4 v;
        if (depthwise)
        {
            v = sDw[cin4 * 9u + c4];
            [ForceUnroll]
            for (uint k = 0; k < 9; ++k)
            {
                v += sDw[c4 * 9u + k] * fetch_input(p + int2(int(k % 3u) - 1, int(k / 3u) - 1), c4);
            }
        }
        else
        {
            v = fetch_input(p, c4);
        }
        vector<half, 4> h = vector<half, 4>(v);
        uint a = pix * cin + c4 * 4u;
        sA[a] = h.x; sA[a + 1u] = h.y; sA[a + 2u] = h.z; sA[a + 3u] = h.w;
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- 3. pointwise 1x1 on cooperative matrices
#if USE_COOPMAT
    uint lanes = WaveGetLaneCount();
    uint subgroups = max(PIXELS / lanes, 1u);
    uint subgroupId = t / lanes;
    uint tiles = (PIXELS / 16u) * pc.coutTiles;
    for (uint tileIndex = subgroupId; tileIndex < tiles; tileIndex += subgroups)
    {
        uint rowTile = tileIndex / pc.coutTiles;
        uint colTile = tileIndex - rowTile * pc.coutTiles;
        MatC acc = MatC(AccT(0.0));
        for (uint k = 0; k < pc.cinTiles; ++k)
        {
            MatA a = MatA.Load<CoopMatMatrixLayout.RowMajor>(sA, rowTile * 16u * cin + k * 16u, cin);
            MatB b = MatB.Load<CoopMatMatrixLayout.RowMajor>(weights, pc.pwWeight + (colTile * pc.cinTiles + k) * 256u, 16u);
            acc = coopMatMulAdd<AccT, false>(a, b, acc);
        }
        acc.Store<CoopMatMatrixLayout.RowMajor>(sC, rowTile * 16u * cout + colTile * 16u, cout);
    }
    GroupMemoryBarrierWithGroupSync();
#endif

    // ---- 4. (scalar: 1x1 dot products) bias, LeakyReLU, skip add, store    (items: pixel x 4 output channels)
    for (uint i = t; i < PIXELS * cout4; i += PIXELS)
    {
        uint pix = i >> cout4Shift;
        uint co4 = i & (cout4 - 1u);
        int2 p = origin + int2(int(pix % TILE), int(pix / TILE));
#if USE_COOPMAT
        uint c = pix * cout + co4 * 4u;
        float4 v = float4(float(sC[c]), float(sC[c + 1u]), float(sC[c + 2u]), float(sC[c + 3u]));
#else
        float4 v = float4(0.0);
        uint aBase = pix * cin;
        for (uint ci = 0; ci < cin; ++ci)
        {
            v += float(sA[aBase + ci]) * float4(sW[(ci << cout4Shift) + co4]);
        }
#endif
        if (p.x >= int(pc.dstW) || p.y >= int(pc.dstH))
        {
            continue;
        }
        v += sBias[co4];
        if ((pc.flags & FLAG_ACTIVATION) != 0u)
        {
            v = select(v >= 0.0, v, LEAKY_SLOPE * v);
        }
        if ((pc.flags & FLAG_SKIP) != 0u)
        {
            v = float4(vector<half, 4>(v)) + float4(skip[nhwc4(uint(p.x), uint(p.y), co4, pc.skipWp, cout)]);
        }
        dst[nhwc4(uint(p.x), uint(p.y), co4, pc.dstWp, cout)] = vector<half, 4>(v);
    }
}