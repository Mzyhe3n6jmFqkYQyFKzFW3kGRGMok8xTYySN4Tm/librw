// The material effect's environment map, for Vulkan.
//
// This is src/d3d/shaders/matfx_env_VS.hlsl and matfx_env_PS.hlsl: the same
// lighting as the stock object program - literally the same function, so the
// two cannot drift - plus the reflection coordinate and a second, additive term
// that Direct3D 9 draws by blending twice.
//
// The pixel half is the two Direct3D 9 passes in one program: the diffuse pass
// premultiplied by its own alpha, the environment pass premultiplied by the
// diffuse alpha so it is hidden where the surface is, and the sum written with
// a blend of one. That is why the draw sets the source blend to BLENDONE while
// this program is bound.
//
// The constants are two blocks: the stock one at b0 (vk/shaders/stockblock.h)
// and this program's own at b1, which is the vertex stage's texMat, colorClamp
// and envColor and the pixel stage's fxparams, exactly as the Direct3D 9 path
// puts them in c41..c46 and c1.

#include "stockblock.h"

cbuffer MatFX : register(b1)
{
	float4x4 texMat;	// inverse camera (position zeroed) * normal2texcoord
	float4 colorClamp;	// zero when the light is applied, one when it is not
	float4 envColor;	// the material colour or the effect's own
	float4 fxparams;	// x coefficient, y disable framebuffer alpha
};

#define shininess (fxparams.x)
#define disableFBA (fxparams.y)

struct VS_in
{
	float4 Position : POSITION;
	float3 Normal : NORMAL;
	// Same declaration order as the stock shader, for the same reason: the
	// order is the attribute location, and the pipeline binds colour at 2 and
	// the texture coordinate at 3.
	float4 Prelight : COLOR0;
	float2 TexCoord : TEXCOORD0;
};

struct VS_out
{
	float4 Position : SV_Position;
	float3 TexCoord0 : TEXCOORD0;	// z is the fog factor
	float2 TexCoord1 : TEXCOORD1;
	float4 Color : COLOR0;
	float4 EnvColor : COLOR1;
};

VS_out VSMatFX(VS_in input)
{
	VS_out output;

	output.Position = mul(combinedMat, input.Position);
	// Direct3D's clip space has +y up and Vulkan's has +y down.
	output.Position.y = -output.Position.y;

	float3 Vertex = mul(worldMat, input.Position).xyz;
	float3 Normal = mul(normalMat, float4(input.Normal, 0.0)).xyz;

	output.TexCoord0.xy = input.TexCoord;
	// The reflection coordinate comes from the world normal, not from the
	// reflection vector: the texture is the sky, indexed by which way the
	// surface faces.
	output.TexCoord1 = mul(texMat, float4(Normal, 1.0)).xy;

	// PS2 clamps before the material colour, and the environment term is taken
	// from the clamped colour *before* the material colour is applied.
	output.Color = clamp(LitColour(input.Prelight, Vertex, Normal), 0.0, 1.0);
	output.EnvColor = max(output.Color, colorClamp)*envColor;
	output.Color *= matCol;

	output.TexCoord0.z = clamp((output.Position.w - fogEnd)*fogRange, fogDisable, 1.0);
	return output;
}

Texture2D tex0 : register(t0, space1);
Texture2D envTex : register(t1, space1);
SamplerState samp0 : register(s0, space2);

float4 PSMatFX(VS_out input) : SV_Target
{
	// The same program serves Direct3D 9's two pixel shaders: the one that
	// multiplies the diffuse texture in and the one that does not. The flag is
	// the material's, exactly as in the stock program, so a mesh with a texture
	// and one without are one pipeline.
	float4 pass1 = input.Color;
	if(alphaParams.z > 0.5)
		pass1 *= tex0.Sample(samp0, input.TexCoord0.xy);

	float4 pass2 = input.EnvColor*shininess*envTex.Sample(samp0, input.TexCoord1);

	// The first pass fogs toward the fog colour, the second toward black: it is
	// an addition, and fog is what it fades into.
	pass1.rgb = lerp(fogColour.rgb, pass1.rgb, input.TexCoord0.z);
	pass2.rgb = lerp(float3(0.0, 0.0, 0.0), pass2.rgb, input.TexCoord0.z);

	// Two Direct3D 9 passes summed: the first with source alpha, the second
	// added on top of what that write. For framebuffer alpha assume the
	// diffuse alpha was written and multiply the second pass by it as well.
	float fba = max(pass1.a, disableFBA);
	float4 color;
	color.rgb = pass1.rgb*pass1.a + pass2.rgb*fba;
	color.a = pass1.a;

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
