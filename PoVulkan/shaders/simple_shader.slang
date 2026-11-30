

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

// Motion of a point that was behind (or on) the previous camera's eye plane, e.g. right after a camera cut: the
// projection is undefined there (w <= 0 gives inf / mirrored UVs). This finite sentinel (RG16F-safe) is far beyond
// the fog reprojection's motion limit, so Pass 2 treats the pixel as a cut (fog_reproject.slang, MOTION_LIMIT_PX).
static const float MOTION_INVALID = 1024.0;
static const float MIN_PREV_W = 1e-4;

float2 motion_vector(VOut input)
{
	if (input.prevClip.w <= MIN_PREV_W)
	{
		return float2(MOTION_INVALID);
	}
	float2 currUV = input.currClip.xy / input.currClip.w * 0.5 + 0.5;
	float2 prevUV = input.prevClip.xy / input.prevClip.w * 0.5 + 0.5;
	return currUV - prevUV;
}

[shader("fragment")]
FOut main(VOut input)
{
	FOut output;
	output.color = float4(input.fragColor * texSampler.Sample(input.fragTexCoord).rgb * 1.0, 1.0);
	output.motion = motion_vector(input);
	return output;
}