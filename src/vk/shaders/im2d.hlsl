// The 2D pipeline's shader, for Vulkan.
//
// This is the same arithmetic the Direct3D 9 shader does and the Direct3D 12
// backend compiles from an inline string (d3d12/d3d12im2d.cpp): the screen
// position is scaled into clip space and then unprojected by the reciprocal
// camera depth in w, the fog factor comes from the camera plane, and a bound
// texture multiplies the vertex colour. A sprite lands on the same pixels on
// both backends because the numbers are the same.
//
// What is Vulkan-specific is only the binding: a cbuffer at b0 is set 0, a
// texture at t0 space1 is set 1, a sampler at s0 space2 is set 2. That is the
// convention make_spirv.py relies on, and the reason the three do not collide.

struct VSIn
{
	float4 pos : POSITION;
	float4 color : COLOR0;
	float2 uv : TEXCOORD0;
};

struct VSOut
{
	float4 pos : SV_Position;
	float4 color : COLOR0;
	float2 uv : TEXCOORD0;
	float fog : TEXCOORD1;
};

cbuffer Im2D : register(b0)
{
	float4 xform;		// xy scale, zw offset
	float4 fogColor;
	float4 fogData;		// start, end, range, disable
	float4 alphaParams;	// func, ref, 0, 0
	float4 useTex;		// 1 when a texture is bound
};

VSOut VSMain(VSIn input)
{
	VSOut o;
	float4 p = input.pos;
	p.xy = p.xy * xform.xy + xform.zw;
	o.fog = clamp((p.w - fogData.y) * fogData.z, fogData.w, 1.0);
	p.xyz *= p.w;
	o.pos = p;
	o.color = input.color;
	o.uv = input.uv;
	return o;
}

Texture2D tex0 : register(t0, space1);
SamplerState samp0 : register(s0, space2);

float4 PSMain(VSOut input) : SV_Target
{
	float4 color = input.color;
	if(useTex.x > 0.5)
		color *= tex0.Sample(samp0, input.uv);
	color.rgb = lerp(fogColor.rgb, color.rgb, input.fog);
	if(alphaParams.x > 0.5)
	{
		if(alphaParams.x < 1.5)
		{
			if(color.a < alphaParams.y)
				discard;
		}
		else
		{
			if(color.a >= alphaParams.y)
				discard;
		}
	}
	return color;
}
