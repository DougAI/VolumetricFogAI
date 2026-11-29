// Depth-only directional-light shadow map pass.
// Compiled offline by compile_fog_shaders.bat:
//   shadow_depth.vs.spv  (entry vsMain, stage vertex)
// Vertex input matches PoMesh's Vertex (location 0 = position, stride 32 bytes).
// Rendered into a D32_SFLOAT 2048x2048 image with an orthographic light projection
// fitted to the scene bounds; no fragment shader (depth-only pipeline).

struct ShadowPushConstants
{
    float4x4 lightModelViewProj; // lightProj * lightView * model (column-major, glm)
};

[[vk::push_constant]] ConstantBuffer<ShadowPushConstants> pc;

struct VsIn
{
    [[vk::location(0)]] float3 position;
};

struct VsOut
{
    float4 position : SV_Position;
};

[shader("vertex")]
VsOut vsMain(VsIn input)
{
    VsOut output;
    output.position = mul(pc.lightModelViewProj, float4(input.position, 1.0));
    return output;
}
