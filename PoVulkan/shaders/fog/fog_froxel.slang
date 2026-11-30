// Froxel volumetric fog: the "modern technique" baseline (Wronski 2014, "Volumetric Fog: Unified compute shader based
// solution to atmospheric scattering"; Hillaire 2015, "Physically based and unified volumetric rendering in Frostbite").
//
// Same medium, light, shadow map, phase function, albedo and ambient term as fog_raymarch.slang, evaluated on a
// camera-aligned 160 x 90 x 64 froxel grid with exponential depth slicing between the near plane and the far plane:
//   csInject     one thread per froxel: sample the medium at a jittered depth inside the froxel (per-frame R1 offset +
//                blue noise), scattering = sigma_s * (L * phase * shadow + ambient), extinction = sigma_t; blend with the
//                previous frame's volume reprojected by world position (exponential history, BLEND weight for the new
//                sample). Output: injected[cur] (rgb in-scatter coefficient, a sigma_t).
//   csIntegrate  one thread per froxel column: front-to-back along the view ray with Hillaire's energy-conserving step
//                S_int = (S - S exp(-sigma_t dt)) / sigma_t. Ray distances are capped at the medium's max distance
//                like the ray marcher. Texel z holds (in-scatter, transmittance) at the far boundary of slice z.
//   csApply      one thread per full-res pixel: trilinear lookup of the integrated volume at the pixel's linear depth,
//                written to fogFull in normalised units (rgb * exposure / intensity, T) like the neural path.
//
// Compiled offline: fog_froxel_{inject,integrate,apply}.cs.spv
//
// Set 0 (one layout shared by the three entry points):
//   0  COMBINED_IMAGE_SAMPLER  scene depth, full res D32 (point)
//   1  COMBINED_IMAGE_SAMPLER  shadow map (point)
//   2  UNIFORM_BUFFER          LightParams
//   3  UNIFORM_BUFFER          FogFrame
//   4  COMBINED_IMAGE_SAMPLER  128x128 blue noise (point)
//   5  COMBINED_IMAGE_SAMPLER  64^3 fbm noise volume (linear, repeat)
//   6  COMBINED_IMAGE_SAMPLER  injected[prev] 3D (linear, clamp)   history
//   7  STORAGE_IMAGE           injected[cur] 3D rgba16f
//   8  STORAGE_IMAGE           integrated 3D rgba16f (written by csIntegrate)
//   9  COMBINED_IMAGE_SAMPLER  integrated 3D (linear, clamp)        read by csApply
//  10  STORAGE_IMAGE           fogFull, full res rgba16f (normalised rgb + T)

import fog_common;
import fog_net_common;

[[vk::binding(0, 0)]] Sampler2D sceneDepth;
[[vk::binding(1, 0)]] Sampler2D shadowMap;
[[vk::binding(2, 0)]] ConstantBuffer<LightParams> light;
[[vk::binding(3, 0)]] ConstantBuffer<FogFrame> frame;
[[vk::binding(4, 0)]] Sampler2D blueNoise;
[[vk::binding(5, 0)]] Sampler3D noiseVolume;
[[vk::binding(6, 0)]] Sampler3D injectedPrev;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> injectedCur;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> integratedOut;
[[vk::binding(9, 0)]] Sampler3D integrated;
[[vk::binding(10, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> fogFullOut;

static const uint3 GRID = uint3(160, 90, 64);
static const float NOISE_TILE_CELLS = 4.0;   // as fog_raymarch.slang

struct FroxelPushConstants
{
    float4x4 prevViewProj;   // previous frame world -> clip (reprojection of the history volume)
    uint historyValid;       // 0 after a cut / resize / mode switch
    float blend;             // weight of the new sample (Frostbite uses ~0.05-0.1)
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<FroxelPushConstants> pc;

float near_plane() { return frame.depthParams.x; }
float far_plane() { return frame.depthParams.y; }

// slice coordinate s in [0, 64] -> linear view depth (exponential slicing)
float slice_depth(float s)
{
    return near_plane() * pow(far_plane() / near_plane(), s / float(GRID.z));
}

// linear view depth -> slice coordinate in [0, 64]
float depth_slice(float d)
{
    return log(max(d, near_plane()) / near_plane()) / log(far_plane() / near_plane()) * float(GRID.z);
}

// world position at screen uv and linear view depth d (glm::perspective, depth 0..1)
float3 world_at(float2 uv, float d)
{
    float n = near_plane();
    float f = far_plane();
    float zNdc = f * (d - n) / (d * (f - n));
    float4 w = mul(frame.invViewProj, float4(uv * 2.0 - 1.0, zNdc, 1.0));
    return w.xyz / w.w;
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

float medium_noise(float3 p)
{
    float noise = 0.5;
    if (frame.medium1.y > 0.0)
    {
        float3 q = (p * frame.medium1.x + frame.wind.xyz * frame.cameraPosTime.w) / NOISE_TILE_CELLS;
        noise = noiseVolume.SampleLevel(q, 0.0).r;
        if (frame.wind.w > 0.0)
        {
            float detail = noiseVolume.SampleLevel(q * 4.37 + float3(0.31, 0.77, 0.53), 0.0).r;
            noise = saturate(noise + frame.wind.w * (detail - 0.5));
        }
    }
    return noise;
}

[shader("compute")]
[numthreads(4, 4, 4)]
void csInject(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= GRID))
    {
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(GRID.xy);
    // jitter the sample depth inside the froxel: per-frame R1 offset + blue noise (decorrelated per slice)
    float blue = blueNoise.Load(int3(int2(id.x + id.z * 37u, id.y + id.z * 71u) & 127, 0)).r;
    float jitter = frac(blue + frame.depthParams.w);
    float3 p = world_at(uv, slice_depth(float(id.z) + jitter));
    float3 camera = frame.cameraPosTime.xyz;
    float3 dir = normalize(p - camera);

    float4 current = float4(0.0);
    if ((frame.frame.w & 1u) != 0u)
    {
        float sigmaT = fog_density(frame, p, medium_noise(p));
        float3 lightRadiance = light.colorIntensity.rgb * light.colorIntensity.a;
        float phase = phase_hg(dot(light.direction.xyz, -dir), frame.medium1.z);
        float3 sigmaS = frame.albedoAmbient.rgb * sigmaT;
        float3 inScatter = sigmaS * (lightRadiance * phase * shadow_visibility(p) + frame.albedoAmbient.a);
        current = float4(inScatter, sigmaT);
    }

    // temporal reprojection of the froxel centre into the previous volume
    float4 result = current;
    if (pc.historyValid != 0u)
    {
        float3 centre = world_at(uv, slice_depth(float(id.z) + 0.5));
        float4 prevClip = mul(pc.prevViewProj, float4(centre, 1.0));
        if (prevClip.w > 1e-4)
        {
            float2 prevUV = prevClip.xy / prevClip.w * 0.5 + 0.5;
            float prevSlice = depth_slice(prevClip.w);   // clip w = linear view depth (perspective)
            float3 uvw = float3(prevUV, prevSlice / float(GRID.z));
            if (all(uvw >= 0.0) && all(uvw <= 1.0))
            {
                float4 history = injectedPrev.SampleLevel(uvw, 0.0);
                if (all(isfinite(history)))
                {
                    result = lerp(history, current, pc.blend);
                }
            }
        }
    }
    injectedCur[id] = result;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csIntegrate(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= GRID.xy))
    {
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) / float2(GRID.xy);
    // ray distance per unit of linear view depth through this column
    float rayScale = length(world_at(uv, 1.0) - frame.cameraPosTime.xyz);
    float maxDistance = frame.medium1.w;
    float3 scattered = float3(0.0);
    float transmittance = 1.0;
    for (uint z = 0; z < GRID.z; ++z)
    {
        float t0 = z == 0u ? 0.0 : slice_depth(float(z)) * rayScale;   // the first slice starts at the camera
        float t1 = min(slice_depth(float(z + 1u)) * rayScale, maxDistance);
        float dt = max(t1 - t0, 0.0);
        float4 v = injectedCur[uint3(id.xy, z)];
        float sigmaT = v.a;
        if (dt > 0.0 && sigmaT > 1e-6)
        {
            float stepT = exp(-sigmaT * dt);
            scattered += transmittance * v.rgb * (1.0 - stepT) / sigmaT;
            transmittance *= stepT;
        }
        integratedOut[uint3(id.xy, z)] = float4(scattered, transmittance);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csApply(uint3 id : SV_DispatchThreadID)
{
    uint2 size = uint2(frame.fullSize.xy);
    if (any(id.xy >= size))
    {
        return;
    }
    float d = linearize_depth(sceneDepth.Load(int3(int2(id.xy), 0)).r, near_plane(), far_plane());
    float s = depth_slice(d);   // boundary index; texel z holds the value at boundary z + 1
    float2 uv = (float2(id.xy) + 0.5) * frame.fullSize.zw;
    float4 fog = integrated.SampleLevel(float3(uv, (max(s, 1.0) - 0.5) / float(GRID.z)), 0.0);
    if (s < 1.0)
    {
        fog = lerp(float4(0.0, 0.0, 0.0, 1.0), fog, s);   // between the camera and the first boundary
    }
    float normalise = RADIANCE_EXPOSURE / max(light.colorIntensity.a, 1e-6);
    fogFullOut[id.xy] = float4(fog.rgb * normalise, fog.a);
}
