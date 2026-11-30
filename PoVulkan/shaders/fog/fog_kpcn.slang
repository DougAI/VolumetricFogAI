// Pass 3c: KPCN reconstruction at half resolution (8x8 threads). Mirrors training/model.py
// decode_head() / apply_kernel3x3() and the temporal blend in denoise_step().
//
//   kernel  = softmax(head[0..8])            3x3 weights, k = ky*3 + kx (offsets kx-1, ky-1)
//   alpha   = max(sigmoid(head[9]), mask)    mask = netInput[9] (1 = history invalid)
//   hidden' = tanh(head[10..13])
//   filtered = sum_k kernel_k * noisy_n(p + offset_k)       noisy_n = (rgb * exposure / intensity, T), clamp-to-edge
//   blended  = alpha * filtered + (1 - alpha) * warpedHistory      -> history[cur] (next frame's history)
//
// MODE_TEMPORAL is the non-neural baseline (training/baseline.py "temporal"): no kernel, alpha =
// max(baselineAlpha, mask), blended = alpha * noisy_n + (1 - alpha) * warpedHistory.
//
// Compiled offline: fog_kpcn.cs.spv (entry csKpcn)
//
// Set 0:
//   0  STORAGE_BUFFER          network head (half, NHWC, 16 channels, padded width)
//   1  STORAGE_BUFFER          network input X (half, NHWC, 16 channels) - mask in channel 9
//   2  COMBINED_IMAGE_SAMPLER  noisy fog, half res RGBA16F (point)
//   3  COMBINED_IMAGE_SAMPLER  warped history, half res RGBA16F (point)
//   4  STORAGE_IMAGE           history[cur] output (rgba16f, normalised radiance)
//   5  STORAGE_IMAGE           hidden[cur] output (rgba16f)
//   6  UNIFORM_BUFFER          LightParams (intensity for the normalisation)

import fog_common;
import fog_net_common;

[[vk::binding(0, 0)]] RWStructuredBuffer<vector<half, 4>> head;      // NHWC half, 4 channels at a time
[[vk::binding(1, 0)]] RWStructuredBuffer<vector<half, 4>> netInput;
[[vk::binding(2, 0)]] Sampler2D noisy;
[[vk::binding(3, 0)]] Sampler2D warpedHistory;
[[vk::binding(4, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> historyOut;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hiddenOut;
[[vk::binding(6, 0)]] ConstantBuffer<LightParams> light;

static const uint MODE_NEURAL = 0;
static const uint MODE_TEMPORAL = 1;

struct KpcnPushConstants
{
    uint width;
    uint height;
    uint paddedWidth;
    uint mode;
    float baselineAlpha;
    float pad0, pad1, pad2;
};
[[vk::push_constant]] ConstantBuffer<KpcnPushConstants> pc;

float4 noisy_normalised(int2 p, float normalise)
{
    p = clamp(p, int2(0), int2(pc.width, pc.height) - 1);
    float4 v = noisy.Load(int3(p, 0));
    return float4(v.rgb * normalise, v.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csKpcn(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= pc.width || id.y >= pc.height)
    {
        return;
    }
    float normalise = RADIANCE_EXPOSURE / max(light.colorIntensity.a, 1e-6);
    uint base = nhwc_index(id.x, id.y, 0, pc.paddedWidth, NET_CHANNELS) / 4u;
    float mask = float(netInput[base + 2].y);   // channel 9
    float4 history = warpedHistory.Load(int3(int2(id.xy), 0));
    int2 p = int2(id.xy);

    float4 blended;
    if (pc.mode == MODE_TEMPORAL)
    {
        float alpha = max(pc.baselineAlpha, mask);
        blended = alpha * noisy_normalised(p, normalise) + (1.0 - alpha) * history;
        hiddenOut[id.xy] = float4(0.0);
    }
    else
    {
        float h[16];
        [ForceUnroll]
        for (uint c = 0; c < 4; ++c)
        {
            float4 q = float4(head[base + c]);
            h[c * 4] = q.x; h[c * 4 + 1] = q.y; h[c * 4 + 2] = q.z; h[c * 4 + 3] = q.w;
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
        blended = alpha * filtered + (1.0 - alpha) * history;
        hiddenOut[id.xy] = float4(tanh(h[10]), tanh(h[11]), tanh(h[12]), tanh(h[13]));
    }
    historyOut[id.xy] = blended;
}
