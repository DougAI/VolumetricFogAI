// Pass 2: depth-aware temporal reprojection + network input packing (half resolution, 8x8 threads).
// Mirrors training/dataset.py reproject() / half_res_motion() and training/model.py build_input().
//
// Compiled offline: fog_reproject.cs.spv (entry csReproject)
//
// Set 0:
//   0  COMBINED_IMAGE_SAMPLER  scene depth, full res D32 (point)                 current frame
//   1  COMBINED_IMAGE_SAMPLER  motion, full res RG16F (point), current UV - previous UV
//   2  COMBINED_IMAGE_SAMPLER  noisy fog, half res RGBA16F (point)              Pass 1 output
//   3  COMBINED_IMAGE_SAMPLER  previous denoised history, half res RGBA16F (bilinear, clamp)
//   4  COMBINED_IMAGE_SAMPLER  previous hidden state, half res RGBA16F (bilinear, clamp)
//   5  COMBINED_IMAGE_SAMPLER  previous half-res linear depth, RGBA16F .r (bilinear, clamp)
//   6  STORAGE_IMAGE           current half-res linear depth (rgba16f, .r)
//   7  STORAGE_IMAGE           warped history (rgba16f), zero where disoccluded
//   8  STORAGE_BUFFER          network input X: half, NHWC, 16 channels, padded width (see LAYOUT.md)
//   9  UNIFORM_BUFFER          FogFrame
//  10  UNIFORM_BUFFER          LightParams
//
// Disocclusion: prevUV outside [0,1]^2, |z - z_prev| > 5% of z, no valid history, non-finite or > 64 px motion,
// or a non-finite history / hidden / previous depth sample => mask = 1,
// warped history and hidden state = 0.

import fog_common;
import fog_net_common;

[[vk::binding(0, 0)]] Sampler2D sceneDepth;
[[vk::binding(1, 0)]] Sampler2D motionFull;
[[vk::binding(2, 0)]] Sampler2D noisy;
[[vk::binding(3, 0)]] Sampler2D prevHistory;
[[vk::binding(4, 0)]] Sampler2D prevHidden;
[[vk::binding(5, 0)]] Sampler2D prevDepthHalf;
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> depthHalfOut;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> warpedHistoryOut;
[[vk::binding(8, 0)]] RWStructuredBuffer<vector<half, 4>> netInput;   // NHWC half, viewed 4 channels at a time
[[vk::binding(9, 0)]] ConstantBuffer<FogFrame> frame;
[[vk::binding(10, 0)]] ConstantBuffer<LightParams> light;

struct ReprojectPushConstants
{
    uint historyValid;   // 0 after a cut / resize / first frame
    uint paddedWidth;    // netInput row pitch in pixels (multiple of 16)
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<ReprojectPushConstants> pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void csReproject(uint3 id : SV_DispatchThreadID)
{
    uint2 halfSize = uint2(frame.halfSize.xy);
    if (any(id.xy >= halfSize))
    {
        return;
    }
    int2 fullMax = int2(frame.fullSize.xy) - 1;
    float n = frame.depthParams.x;
    float f = frame.depthParams.y;

    // nearest surface of the 2x2 footprint; its motion vector (first minimum in dy-major order)
    float rawMin = 2.0;
    int2 best = int2(0);
    for (int dy = 0; dy < 2; ++dy)
    {
        for (int dx = 0; dx < 2; ++dx)
        {
            int2 p = min(int2(id.xy) * 2 + int2(dx, dy), fullMax);
            float d = sceneDepth.Load(int3(p, 0)).r;
            if (d < rawMin)
            {
                rawMin = d;
                best = p;
            }
        }
    }
    float z = float(half(linearize_depth(rawMin, n, f)));      // captured/training depth is fp16
    float2 motionUV = motionFull.Load(int3(best, 0)).rg;
    float2 motionRaw = motionUV * frame.halfSize.xy;
    // Motion is non-finite or huge where a point was behind the previous camera (e.g. after a camera cut). The fp16
    // network would overflow to NaN, and the NaN would then live on in the recurrent history / hidden state.
    // Such pixels count as disoccluded and get zero motion; training data never exceeds ~20 px.
    bool motionBad = any(!isfinite(motionRaw)) || any(abs(motionRaw) > MOTION_LIMIT_PX);
    float2 motionPx = motionBad ? float2(0.0) : float2(vector<half, 2>(motionRaw)); // half-res pixels, fp16 like the training data
    depthHalfOut[id.xy] = float4(z, 0.0, 0.0, 0.0);

    float2 uv = (float2(id.xy) + 0.5) * frame.halfSize.zw;
    float2 prevUV = uv - motionPx * frame.halfSize.zw;
    bool outside = any(prevUV < 0.0) || any(prevUV > 1.0);
    float prevZ = prevDepthHalf.SampleLevel(prevUV, 0.0).r;
    bool rejected = abs(z - prevZ) > DISOCCLUSION_THRESHOLD * z;
    float4 history = prevHistory.SampleLevel(prevUV, 0.0);
    float4 hidden = prevHidden.SampleLevel(prevUV, 0.0);
    bool finiteHistory = all(isfinite(history)) && all(isfinite(hidden)) && isfinite(prevZ);
    bool invalid = pc.historyValid == 0u || motionBad || outside || rejected || !finiteHistory;
    float mask = invalid ? 1.0 : 0.0;
    // select, not a multiply by (1 - mask): NaN * 0 is NaN
    history = invalid ? float4(0.0) : history;
    hidden = invalid ? float4(0.0) : hidden;
    warpedHistoryOut[id.xy] = history;

    float normalise = RADIANCE_EXPOSURE / max(light.colorIntensity.a, 1e-6);
    float3 noisyRgb = noisy.Load(int3(int2(id.xy), 0)).rgb * normalise;

    float x[16];
    x[0] = tonemap(noisyRgb.r);
    x[1] = tonemap(noisyRgb.g);
    x[2] = tonemap(noisyRgb.b);
    x[3] = z / FAR_PLANE;
    x[4] = motionPx.x * MOTION_INPUT_SCALE;
    x[5] = motionPx.y * MOTION_INPUT_SCALE;
    x[6] = tonemap(history.r);
    x[7] = tonemap(history.g);
    x[8] = tonemap(history.b);
    x[9] = mask;
    x[10] = hidden.x;
    x[11] = hidden.y;
    x[12] = hidden.z;
    x[13] = hidden.w;
    x[14] = 0.0;
    x[15] = 0.0;
    uint base = nhwc_index(id.x, id.y, 0, pc.paddedWidth, NET_CHANNELS) / 4u;
    [ForceUnroll]
    for (uint c = 0; c < 4; ++c)
    {
        netInput[base + c] = vector<half, 4>(half(x[c * 4]), half(x[c * 4 + 1]), half(x[c * 4 + 2]), half(x[c * 4 + 3]));
    }
}
