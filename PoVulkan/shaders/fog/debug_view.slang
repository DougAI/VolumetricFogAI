// Full-screen present / debug visualisation pass: draws the final image (or a debug source)
// into the swapchain's MSAA colour target, which the ImGui pass then resolves.
// Compiled offline by compile_fog_shaders.bat:
//   debug_view.vs.spv (entry vsMain, stage vertex)
//   debug_view.fs.spv (entry fsMain, stage fragment)
//
// Set 0:
//   binding 0 : COMBINED_IMAGE_SAMPLER  source texture (depth, motion or shadow map)
// Push constants: mode + parameters (see DebugPushConstants).

static const uint MODE_DEPTH  = 1; // single-sample resolved scene depth, linearised
static const uint MODE_MOTION = 2; // RG16F screen-space motion (current UV - previous UV)
static const uint MODE_SHADOW = 3; // shadow map depth (already linear: orthographic)
static const uint MODE_COLOR  = 4; // RGBA16F buffers (final image, fog in-scatter), rgb * scale
static const uint MODE_ALPHA  = 5; // alpha channel (fog transmittance)

struct DebugPushConstants
{
    uint mode;
    float nearPlane;
    float farPlane;
    float scale;      // motion: UV-units -> colour gain; shadow/depth: contrast
};

[[vk::push_constant]] ConstantBuffer<DebugPushConstants> pc;
[[vk::binding(0, 0)]] Sampler2D sourceTexture;

struct VsOut
{
    float4 position : SV_Position;
    float2 uv;
};

// One oversized triangle covering the screen, no vertex buffer.
[shader("vertex")]
// SV_VulkanVertexID = gl_VertexIndex directly (SV_VertexID would subtract BaseVertex and need DrawParameters)
VsOut vsMain(uint vertexId : SV_VulkanVertexID)
{
    VsOut output;
    float2 uv = float2(float((vertexId << 1) & 2), float(vertexId & 2));
    output.uv = uv;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

float linearize_depth(float d, float n, float f)
{
    // glm::perspective with GLM_FORCE_DEPTH_ZERO_TO_ONE: d = f(z - n) / (z (f - n))
    return n * f / (f - d * (f - n));
}

[shader("fragment")]
float4 fsMain(VsOut input) : SV_Target
{
    float4 s = sourceTexture.SampleLevel(input.uv, 0.0);
    float3 c = float3(0.0);
    if (pc.mode == MODE_DEPTH)
    {
        float z = linearize_depth(s.r, pc.nearPlane, pc.farPlane);
        float t = saturate((z - pc.nearPlane) / (pc.farPlane - pc.nearPlane));
        t = pow(t, 1.0 / max(pc.scale, 1e-3));
        c = (s.r >= 1.0) ? float3(0.05, 0.05, 0.1) : float3(1.0 - t);
    }
    else if (pc.mode == MODE_MOTION)
    {
        // signed encoding: grey = no motion, red/green = +x/+y screen motion (UV units * gain)
        float2 m = s.rg * pc.scale;
        c = float3(saturate(0.5 + m.x), saturate(0.5 + m.y), 0.5);
    }
    else if (pc.mode == MODE_SHADOW)
    {
        c = float3(pow(saturate(s.r), max(pc.scale, 1e-3)));
    }
    else if (pc.mode == MODE_ALPHA)
    {
        c = float3(s.a);
    }
    else
    {
        c = s.rgb * pc.scale;
    }
    return float4(c, 1.0);
}
