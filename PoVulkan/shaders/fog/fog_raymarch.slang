// Pass 1: cheap 1-spp ray-marched single-scattering fog (half resolution), and the
// progressive full-resolution reference used as training ground truth.
//
// Compiled offline by compile_fog_shaders.bat:
//   fog_raymarch_noisy.cs.spv      entry csNoisy      (8x8 threads, one per half-res pixel)
//   fog_raymarch_reference.cs.spv  entry csReference  (8x8 threads, one per full-res pixel)
//
// Set 0 (one VkDescriptorSetLayout shared by both entry points):
//   binding 0 : COMBINED_IMAGE_SAMPLER  full-res scene depth (D32, single-sample resolve)
//   binding 1 : COMBINED_IMAGE_SAMPLER  directional-light shadow map (D32, orthographic)
//   binding 2 : UNIFORM_BUFFER          LightParams
//   binding 3 : UNIFORM_BUFFER          FogFrame
//   binding 4 : COMBINED_IMAGE_SAMPLER  128x128 R8 blue noise (void-and-cluster)
//   binding 5 : STORAGE_IMAGE           noisy output, half res RGBA16F (rgb in-scatter, a transmittance)
//   binding 6 : STORAGE_IMAGE           reference accumulation, full res RGBA32F (sum over samples)
//   binding 7 : COMBINED_IMAGE_SAMPLER  64^3 R8 tileable fbm noise volume (trilinear, repeat)
//
// Integration follows Hillaire 2015 ("Physically based and unified volumetric rendering in
// Frostbite"): per step, S_int = (S - S * exp(-sigma_t * dt)) / sigma_t, accumulated with the
// running transmittance, which stays energy conserving for large steps.

import fog_common;

[[vk::binding(0, 0)]] Sampler2D sceneDepth;
[[vk::binding(1, 0)]] Sampler2D shadowMap;
[[vk::binding(2, 0)]] ConstantBuffer<LightParams> light;
[[vk::binding(3, 0)]] ConstantBuffer<FogFrame> frame;
[[vk::binding(4, 0)]] Sampler2D blueNoise;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> noisyOut;
[[vk::binding(6, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> referenceAccum;
[[vk::binding(7, 0)]] Sampler3D noiseVolume;

// One noise-volume tile spans 4 base-octave lattice cells.
static const float NOISE_TILE_CELLS = 4.0;

struct MarchPushConstants
{
    uint sampleIndex;   // reference: index of this sample (decorrelates the random offsets)
    uint sampleCount;   // reference: number of samples already in referenceAccum (0 = overwrite)
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<MarchPushConstants> pc;

float load_depth(int2 p)
{
    int2 maxP = int2(frame.fullSize.xy) - 1;
    return sceneDepth.Load(int3(clamp(p, int2(0), maxP), 0)).r;
}

float shadow_visibility(float3 worldPos)
{
    float4 lp = mul(light.lightViewProj, float4(worldPos, 1.0));
    float3 ndc = lp.xyz / lp.w;
    float2 uv = ndc.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || ndc.z > 1.0)
    {
        return 1.0;
    }
    float occluder = shadowMap.SampleLevel(uv, 0.0).r;
    return (ndc.z - light.shadowParams.y) <= occluder ? 1.0 : 0.0;
}

// Returns (in-scattered radiance, transmittance) along the primary ray through 'uv' up to the
// surface at NDC depth 'depth' (1 = sky), using 'steps' samples offset by 'jitter' in [0,1).
float4 march(float2 uv, float depth, float jitter, uint steps)
{
    float2 ndc = uv * 2.0 - 1.0;
    float4 surface = mul(frame.invViewProj, float4(ndc, depth, 1.0));
    float3 surfacePos = surface.xyz / surface.w;
    float3 camera = frame.cameraPosTime.xyz;
    float3 toSurface = surfacePos - camera;
    float dist = length(toSurface);
    float3 dir = toSurface / max(dist, 1e-6);
    float maxDistance = frame.medium1.w;
    float tMax = depth >= 1.0 ? maxDistance : min(dist, maxDistance);

    float3 lightRadiance = light.colorIntensity.rgb * light.colorIntensity.a;
    float phase = phase_hg(dot(light.direction.xyz, -dir), frame.medium1.z);
    float3 albedo = frame.albedoAmbient.rgb;
    float ambient = frame.albedoAmbient.a;

    float dt = tMax / float(steps);
    float transmittance = 1.0;
    float3 scattered = float3(0.0);
    for (uint i = 0; i < steps; ++i)
    {
        float t = (float(i) + jitter) * dt;
        float3 p = camera + dir * t;
        float noise = 0.5;
        if (frame.medium1.y > 0.0)
        {
            float3 q = (p * frame.medium1.x + frame.wind.xyz * frame.cameraPosTime.w) / NOISE_TILE_CELLS;
            noise = noiseVolume.SampleLevel(q, 0.0).r;
            if (frame.wind.w > 0.0)
            {
                // higher-frequency detail octave (same tileable volume, rotated offset) for sharper wisps
                float detail = noiseVolume.SampleLevel(q * 4.37 + float3(0.31, 0.77, 0.53), 0.0).r;
                noise = saturate(noise + frame.wind.w * (detail - 0.5));
            }
        }
        float sigmaT = fog_density(frame, p, noise);
        if (sigmaT > 1e-6)
        {
            float visibility = shadow_visibility(p);
            float3 sigmaS = albedo * sigmaT;
            float3 inScatter = sigmaS * (lightRadiance * phase * visibility + ambient);
            float stepTransmittance = exp(-sigmaT * dt);
            scattered += transmittance * inScatter * (1.0 - stepTransmittance) / sigmaT;
            transmittance *= stepTransmittance;
        }
    }
    return float4(scattered, transmittance);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csNoisy(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(frame.halfSize.xy)))
    {
        return;
    }
    if ((frame.frame.w & 1u) == 0u)
    {
        noisyOut[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    // nearest surface of the 2x2 full-res footprint (conservative: fog never passes through geometry)
    int2 full = int2(id.xy) * 2;
    float depth = min(min(load_depth(full), load_depth(full + int2(1, 0))),
                      min(load_depth(full + int2(0, 1)), load_depth(full + int2(1, 1))));
    float2 uv = (float2(id.xy) + 0.5) * frame.halfSize.zw;
    // spatio-temporal blue noise: per-pixel rank + per-frame golden-ratio (R1) offset
    float blue = blueNoise.Load(int3(int2(id.xy) & 127, 0)).r;
    float jitter = frac(blue + frame.depthParams.w);
    noisyOut[id.xy] = march(uv, depth, jitter, frame.frame.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csReference(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(frame.fullSize.xy)))
    {
        return;
    }
    float4 result = float4(0.0, 0.0, 0.0, 1.0);
    if ((frame.frame.w & 1u) != 0u)
    {
        float depth = load_depth(int2(id.xy));
        float2 uv = (float2(id.xy) + 0.5) * frame.fullSize.zw;
        uint seed = pcg(id.x + pcg(id.y + pcg(pc.sampleIndex * 9781u + 12345u)));
        float jitter = hash_to_unit(seed);
        result = march(uv, depth, jitter, frame.frame.z);
    }
    float4 previous = pc.sampleCount == 0u ? float4(0.0) : referenceAccum[id.xy];
    referenceAccum[id.xy] = previous + result;
}
