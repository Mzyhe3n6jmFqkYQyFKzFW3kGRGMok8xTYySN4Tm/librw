// The object pipeline's shader: geometry, Im3D and the sky's flat pass.
//
// This is the same arithmetic as the Direct3D 12 backend's inline object shader
// (d3d12/d3d12obj.cpp) and as the Direct3D 9 default shader: one combined
// world*view*proj matrix, the vertex colour times the texture, the camera's fog
// and an alpha test. Lighting is not here yet - a surface is its prelight and
// its texture, which is what "position + colour" means in this phase.
//
// The one Vulkan-specific line is the y negation after the transform: clip
// space points down here, so a Direct3D projection that puts the world upright
// would render it upside down. Doing it on the clip position keeps the matrix
// the engine computed exactly the matrix the other backends use.

struct VSIn
{
	float3 pos : POSITION;
	float3 normal : NORMAL;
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

cbuffer Object : register(b0)
{
	float4x4 transform;	// world * view * proj, row-major floats
	float4 matColour;
	float4 alphaParams;	// alpha func, ref, use texture, 0
	float4 fogColor;
	float4 fogData;		// start, end, range, disable
};

VSOut VSMain(VSIn i)
{
	VSOut o;
	float4 p = mul(transform, float4(i.pos, 1.0));
	// Direct3D's clip space has +y up and Vulkan's has +y down.
	p.y = -p.y;
	o.pos = p;
	o.color = i.color * matColour;
	o.uv = i.uv;
	o.fog = clamp((p.w - fogData.y) * fogData.z, fogData.w, 1.0);
	return o;
}

Texture2D tex0 : register(t0, space1);
SamplerState samp0 : register(s0, space2);

float4 PSMain(VSOut i) : SV_Target
{
	float4 c = i.color;
	if(alphaParams.z > 0.5)
		c *= tex0.Sample(samp0, i.uv);
	c.rgb = lerp(fogColor.rgb, c.rgb, i.fog);
	if(alphaParams.x > 0.5)
	{
		if(alphaParams.x < 1.5)
		{
			if(c.a < alphaParams.y)
				discard;
		}
		else
		{
			if(c.a >= alphaParams.y)
				discard;
		}
	}
	return c;
}
