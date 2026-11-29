

struct MatrixParameters
{
	float4x4 model;
	float4x4 view;
	float4x4 proj;
	float4x4 prevModel;     // previous frame model matrix
	float4x4 prevViewProj;  // previous frame proj * view
}


struct Vertex
{
	float3 position;
	float3 color;
	float2 uv;
}

struct VOut
{
	float4 position : SV_POSITION;
	float3 fragColor;
	float2 fragTexCoord;
	float4 currClip;  // for screen-space motion vectors
	float4 prevClip;
}

ConstantBuffer<MatrixParameters> ubo;


[shader("vertex")]
VOut main(Vertex input)
{
	VOut output;
	output.position = mul(ubo.proj, mul(ubo.view, mul(ubo.model, float4(input.position, 1.0))));
	output.fragColor = input.color;
	output.fragTexCoord = input.uv;
	output.currClip = output.position;
	output.prevClip = mul(ubo.prevViewProj, mul(ubo.prevModel, float4(input.position, 1.0)));
	return output;
}

uniform Sampler2D texSampler;

struct FOut
{
	float4 color : SV_TARGET0;
	float2 motion : SV_TARGET1; // current UV - previous UV (RG16F)
}

float2 motion_vector(VOut input)
{
	float2 currUV = input.currClip.xy / input.currClip.w * 0.5 + 0.5;
	float2 prevUV = input.prevClip.xy / input.prevClip.w * 0.5 + 0.5;
	return currUV - prevUV;
}

[shader("fragment")]
FOut main(VOut input)
{
	FOut output;
	output.color = float4(0.0, 0.0, 0.00, 1.00);
	output.color.xyz = length(input.fragColor * texSampler.Sample(input.fragTexCoord).rgb * 1.0);
	output.motion = motion_vector(input);
	return output;
}