// Full-resolution composite: final = sceneColor * T + inScatter.
//
// Fog sources:
//   SOURCE_NONE       scene only
//   SOURCE_NOISY      half-res 1-spp fog, plain bilinear upsample (raw)
//   SOURCE_REFERENCE  accumulated full-res reference
//   SOURCE_TEMPORAL   temporal-accumulation baseline history, depth-aware bilateral upsample
//   SOURCE_NEURAL     neural (KPCN) history, depth-aware bilateral upsample
//   SOURCE_FROXEL     froxel volume baseline, already applied at full res into fogFull (binding 7)
// Temporal / neural histories are in normalised radiance (rgb * exposure / intensity); they are
// de-normalised here. The bilateral upsample mirrors training/model.py bilateral_upsample().
//
// Compiled offline: fog_composite.cs.spv (entry csComposite, 8x8)
//
// Set 0:
//   0  COMBINED_IMAGE_SAMPLER  scene colour, full res RGBA16F (point)
//   1  COMBINED_IMAGE_SAMPLER  noisy fog, half res RGBA16F (bilinear)
//   2  STORAGE_IMAGE           reference accumulation, full res RGBA32F (sum)
//   3  STORAGE_IMAGE           final output, full res RGBA16F
//   4  COMBINED_IMAGE_SAMPLER  history[cur], half res RGBA16F (point)
//   5  COMBINED_IMAGE_SAMPLER  half-res linear depth[cur] (.r, point)
//   6  COMBINED_IMAGE_SAMPLER  scene depth, full res D32 (point)
//   7  STORAGE_IMAGE           upsampled fog (normalised rgb + T), full res RGBA16F (debug / dump)
//   8  UNIFORM_BUFFER          LightParams

import fog_common;
import fog_net_common;

[[vk::binding(0, 0)]] Sampler2D sceneColor;
[[vk::binding(1, 0)]] Sampler2D fogHalf;
[[vk::binding(2, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> referenceAccum;
[[vk::binding(3, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> finalOut;
[[vk::binding(4, 0)]] Sampler2D historyHalf;
[[vk::binding(5, 0)]] Sampler2D depthHalf;
[[vk::binding(6, 0)]] Sampler2D sceneDepth;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> fogFullOut;
[[vk::binding(8, 0)]] ConstantBuffer<LightParams> light;

static const uint SOURCE_NONE = 0;
static const uint SOURCE_NOISY = 1;
static const uint SOURCE_REFERENCE = 2;
static const uint SOURCE_TEMPORAL = 3;
static const uint SOURCE_NEURAL = 4;
static const uint SOURCE_FROXEL = 5;   // fogFull written by fog_froxel.slang csApply (normalised)

struct CompositePushConstants
{
    uint2 size;
    uint source;
    uint referenceSamples;
    uint2 halfSize;
    float nearPlane;
    float farPlane;
};
[[vk::push_constant]] ConstantBuffer<CompositePushConstants> pc;

float4 bilateral_upsample(int2 p)
{
    int2 hmax = int2(pc.halfSize) - 1;
    float zFull = float(half(linearize_depth(sceneDepth.Load(int3(p, 0)).r, pc.nearPlane, pc.farPlane)));
    float2 f = (float2(p) + 0.5) / 2.0 - 0.5;
    int2 i0 = clamp(int2(floor(f)), int2(0), hmax);
    int2 i1 = min(i0 + 1, hmax);
    float2 t = saturate(f - floor(f));
    t = select(f < 0.0, float2(0.0), t);

    float4 acc = float4(0.0);
    float4 bil = float4(0.0);
    float wsum = 0.0;
    [ForceUnroll]
    for (int j = 0; j < 4; ++j)
    {
        int2 q = int2((j & 1) != 0 ? i1.x : i0.x, (j & 2) != 0 ? i1.y : i0.y);
        float wx = (j & 1) != 0 ? t.x : 1.0 - t.x;
        float wy = (j & 2) != 0 ? t.y : 1.0 - t.y;
        float wb = wx * wy;
        float zHalf = depthHalf.Load(int3(q, 0)).r;
        float wd = exp(-abs(zFull - zHalf) / (UPSAMPLE_DEPTH_SIGMA * zFull + 1e-6));
        float4 v = historyHalf.Load(int3(q, 0));
        acc += wb * wd * v;
        wsum += wb * wd;
        bil += wb * v;
    }
    return wsum > 1e-4 ? acc / max(wsum, 1e-4) : bil;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csComposite(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= pc.size))
    {
        return;
    }
    float3 scene = sceneColor.Load(int3(int2(id.xy), 0)).rgb;
    float4 fog = float4(0.0, 0.0, 0.0, 1.0);
    if (pc.source == SOURCE_NOISY)
    {
        float2 uv = (float2(id.xy) + 0.5) / float2(pc.size);
        fog = fogHalf.SampleLevel(uv, 0.0);
    }
    else if (pc.source == SOURCE_REFERENCE && pc.referenceSamples > 0u)
    {
        fog = referenceAccum[id.xy] / float(pc.referenceSamples);
    }
    else if (pc.source == SOURCE_TEMPORAL || pc.source == SOURCE_NEURAL)
    {
        float4 normalised = bilateral_upsample(int2(id.xy));
        fogFullOut[id.xy] = normalised;
        float denormalise = max(light.colorIntensity.a, 1e-6) / RADIANCE_EXPOSURE;
        fog = float4(normalised.rgb * denormalise, normalised.a);
    }
    else if (pc.source == SOURCE_FROXEL)
    {
        float4 normalised = fogFullOut[id.xy];
        float denormalise = max(light.colorIntensity.a, 1e-6) / RADIANCE_EXPOSURE;
        fog = float4(normalised.rgb * denormalise, normalised.a);
    }
    finalOut[id.xy] = float4(scene * fog.a + fog.rgb, 1.0);
}
