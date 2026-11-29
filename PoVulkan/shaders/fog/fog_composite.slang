// Full-resolution composite: final = sceneColor * T + inScatter.
// (Placeholder upsampling: plain bilinear from the half-res noisy fog. The neural denoiser /
//  KPCN + depth-aware upsample replace this in later passes.)
//
// Compiled offline by compile_fog_shaders.bat: fog_composite.cs.spv (entry csComposite, 8x8)
//
// Set 0:
//   binding 0 : COMBINED_IMAGE_SAMPLER  scene colour, full res RGBA16F (point)
//   binding 1 : COMBINED_IMAGE_SAMPLER  noisy fog, half res RGBA16F (bilinear)
//   binding 2 : STORAGE_IMAGE           reference accumulation, full res RGBA32F (sum)
//   binding 3 : STORAGE_IMAGE           final output, full res RGBA16F

[[vk::binding(0, 0)]] Sampler2D sceneColor;
[[vk::binding(1, 0)]] Sampler2D fogHalf;
[[vk::binding(2, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> referenceAccum;
[[vk::binding(3, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> finalOut;

static const uint SOURCE_NONE = 0;      // scene only
static const uint SOURCE_NOISY = 1;     // half-res 1-spp fog, bilinear
static const uint SOURCE_REFERENCE = 2; // accumulated full-res reference

struct CompositePushConstants
{
    uint2 size;
    uint source;
    uint referenceSamples;
};
[[vk::push_constant]] ConstantBuffer<CompositePushConstants> pc;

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
    finalOut[id.xy] = float4(scene * fog.a + fog.rgb, 1.0);
}
