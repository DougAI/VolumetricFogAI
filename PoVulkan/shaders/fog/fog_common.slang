// Shared declarations for the volumetric fog passes (included by fog_raymarch.slang).
// Matches SPoFogLightUbo / SPoFogFrameUbo in PoFogScene.h (std140, column-major).

module fog_common;

public struct LightParams
{
    public float4x4 lightViewProj;  // world -> light clip (orthographic, y flipped)
    public float4 direction;        // xyz: direction the light travels
    public float4 colorIntensity;   // rgb colour, a intensity
    public float4 sceneSphere;      // xyz centre, w radius
    public float4 shadowParams;     // x 1/size, y depth bias
};

public struct FogFrame
{
    public float4x4 invViewProj;    // NDC (x,y in [-1,1] with y down, z in [0,1]) -> world
    public float4 cameraPosTime;    // xyz camera position, w sim time (s)
    public float4 fullSize;         // xy full-res size, zw 1/size
    public float4 halfSize;         // xy half-res size, zw 1/size
    public uint4 frame;             // x frame index, y noisy steps, z reference steps, w flags (bit0 fog enabled)
    public float4 medium0;          // x base density, y height-fog density, z height falloff, w height reference (z)
    public float4 medium1;          // x noise scale, y noise strength, z HG anisotropy g, w max distance
    public float4 albedoAmbient;    // rgb single-scattering albedo, a ambient radiance
    public float4 wind;             // xyz noise wind velocity, w detail octave amplitude
    public float4 depthParams;      // x near, y far, z unused, w per-frame R1 jitter offset in [0,1)
};

public static const float PI = 3.14159265358979;

// Henyey-Greenstein phase function, normalised over the sphere.
public float phase_hg(float cosTheta, float g)
{
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// PCG hash (Jarzynski & Olano 2020)
public uint pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public float hash_to_unit(uint v)
{
    return float(pcg(v) >> 8) * (1.0 / 16777216.0);
}

float hash3(int3 p)
{
    uint h = pcg(uint(p.x) + pcg(uint(p.y) + pcg(uint(p.z))));
    return float(h >> 8) * (1.0 / 16777216.0);
}

// Trilinear value noise in [0,1]
float value_noise(float3 p)
{
    int3 i = int3(floor(p));
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash3(i + int3(0, 0, 0));
    float n100 = hash3(i + int3(1, 0, 0));
    float n010 = hash3(i + int3(0, 1, 0));
    float n110 = hash3(i + int3(1, 1, 0));
    float n001 = hash3(i + int3(0, 0, 1));
    float n101 = hash3(i + int3(1, 0, 1));
    float n011 = hash3(i + int3(0, 1, 1));
    float n111 = hash3(i + int3(1, 1, 1));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

public float fbm3(float3 p)
{
    float sum = 0.0;
    float amp = 0.5;
    for (int octave = 0; octave < 3; ++octave)
    {
        sum += amp * value_noise(p);
        p = p * 2.03 + float3(17.1, 9.7, 3.3);
        amp *= 0.5;
    }
    return sum / 0.875;
}

// Extinction coefficient sigma_t at world position p (z up). 'noise' is the fbm value in [0,1]
// (baked into a tileable 64^3 volume on the CPU, see PoFogScene.cpp bake_noise_volume).
public float fog_density(FogFrame f, float3 p, float noise)
{
    float base = f.medium0.x;
    float height = f.medium0.y * exp(-f.medium0.z * max(p.z - f.medium0.w, -2.0));
    float density = base + height;
    float strength = f.medium1.y;
    if (strength > 0.0)
    {
        density *= saturate(1.0 + strength * (2.0 * noise - 1.0));
    }
    return density;
}
