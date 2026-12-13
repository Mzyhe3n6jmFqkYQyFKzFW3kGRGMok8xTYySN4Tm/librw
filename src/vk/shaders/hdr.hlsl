// Coral's HDR resolve, for Vulkan: the frame's floating point target sampled
// into the swap chain image through an exposure, a tone curve and the display
// encoding.
//
// This is the Direct3D 12 backend's PSTone pass (d3d12/d3d12coral.cpp) without
// its bloom terms, because the port is the curve and the exposure and nothing
// else yet: the same ACES (Narkowicz) and extended Reinhard expressions, the
// same hue-preserving max-channel application, the same normalisation at the
// white point, and the same `pow(x, 1/2.2)` at the end - the swap chain is
// B8G8R8A8_UNORM, so the encode is this pass's job.
//
// What the two backends disagree about is only where the frame is encoded. The
// coral shader writes *linear* values when the frame's `hdrTarget` is 1
// (coral.hlsl's misc.y), which is what this pass curves; the 2D, the radar and
// the fonts never come through here, they are drawn onto the swap chain image
// after the resolve and stay display space.
//
// The binding is the convention make_spirv.py relies on and the other shaders
// use: a cbuffer at b0 is set 0, a texture at t0 space1 is set 1, a sampler at
// s0 space2 is set 2.

cbuffer Resolve : register(b0)
{
	// x: exposure, y: bloom strength, z: tone map (0 none, 1 ACES,
	// 2 Reinhard), w: the curve's white point.
	float4 params;
};

Texture2D sceneTex : register(t0, space1);
SamplerState sceneSamp : register(s0, space2);

struct VSOut
{
	float4 pos : SV_Position;
	float2 uv : TEXCOORD0;
};

// One triangle over the whole image, no vertex buffer: the three corners are
// the clip space box expanded to -1..3 so the diagonal covers every pixel.
// Vulkan's clip space has +y down, and the scene image was drawn through the
// same convention, so v = 0 is the top row of both and the picture is not
// flipped.
VSOut VSMain(uint id : SV_VertexID)
{
	VSOut o;
	float2 p = float2(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0);
	o.pos = float4(p, 0.0, 1.0);
	o.uv = float2((p.x + 1.0)*0.5, (p.y + 1.0)*0.5);
	return o;
}

float AcesY(float x)
{
	x = max(x, 0.0);
	return saturate((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14));
}

float ReinhardY(float x, float white)
{
	x = max(x, 0.0);
	return saturate(x*(1.0 + x/(white*white))/(1.0 + x));
}

// The curve on the largest channel, with all three scaled by the same factor:
// the ratios between the channels, which is the hue and the saturation, are
// untouched by construction. The Direct3D 9 resolve applies the curve per
// channel, which pulls a saturated highlight towards white; the Direct3D 12
// resolve does this instead, and both halves of Coral must agree.
float3 HueCurve(float3 c)
{
	float m = max(c.r, max(c.g, c.b));
	float curved;
	// Normalised at the white point, not at one: white is the light that should
	// read as white, and the frame is scene referred, so the sun at noon sits
	// well above a white surface. The game's ToneCurve::AcesWhite / ReinhardWhite
	// are the same two expressions.
	if(params.z > 1.5)
		curved = ReinhardY(m, params.w)/ReinhardY(params.w, params.w);
	else
		curved = AcesY(m)/AcesY(params.w);
	return c*(curved/max(m, 1e-5));
}

float4 PSMain(VSOut i) : SV_Target
{
	// Exposure in linear light. The bloom strength is accepted and unused: this
	// backend has no bright/blur pair yet, so a [Coral] Bloom above zero changes
	// nothing here - see the note in CoralHDR.cpp.
	float3 c = sceneTex.Sample(sceneSamp, i.uv).rgb*params.x;
	// Mode 0 is "none": the exposure and the encode, no curve.
	float3 outColour = saturate(c);
	if(params.z > 0.5)
		outColour = HueCurve(c);
	return float4(pow(max(outColour, 0.0), 1.0/2.2), 1.0);
}
