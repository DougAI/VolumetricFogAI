// Camera-reprojection motion for pixels the scene geometry did not cover (sky / far plane).
// Drawn as a full-screen triangle at depth 1.0 inside the main scene pass, after the scene draws,
// with depth test LESS_OR_EQUAL and no depth write, so it only touches pixels still at the cleared
// depth. Colour attachment 0 is masked off; attachment 1 (RG16F motion) receives
// currentUV - previousUV of the far-plane point, so the motion buffer is valid everywhere.
//
// Compiled offline by compile_fog_shaders.bat:
//   sky_motion.vs.spv (entry vsMain), sky_motion.fs.spv (entry fsMain)
// No descriptor sets. Push constants: SkyMotionPushConstants (80 bytes).

struct SkyMotionPushConstants
{
    float4x4 currentToPreviousClip; // prevViewProj * inverse(viewProj)
    float4 viewport;                // xy size, zw 1/size
};
[[vk::push_constant]] ConstantBuffer<SkyMotionPushConstants> pc;

struct VsOut
{
    float4 position : SV_Position;
};

[shader("vertex")]
VsOut vsMain(uint vertexId : SV_VulkanVertexID)
{
    VsOut output;
    float2 uv = float2(float((vertexId << 1) & 2), float(vertexId & 2));
    output.position = float4(uv * 2.0 - 1.0, 1.0, 1.0); // far plane
    return output;
}

struct FsOut
{
    float4 color : SV_Target0;  // masked (write mask 0)
    float2 motion : SV_Target1;
};

[shader("fragment")]
FsOut fsMain(VsOut input)
{
    float2 uv = input.position.xy * pc.viewport.zw;
    float4 previous = mul(pc.currentToPreviousClip, float4(uv * 2.0 - 1.0, 1.0, 1.0));
    FsOut output;
    output.color = float4(0.0);
    if (previous.w <= 1e-4)
    {
        // direction behind the previous camera (camera cut / > 90 degree turn): same sentinel as simple_shader.slang,
        // which the fog reprojection treats as a cut
        output.motion = float2(1024.0);
        return output;
    }
    float2 previousUV = previous.xy / previous.w * 0.5 + 0.5;
    output.motion = uv - previousUV;
    return output;
}
