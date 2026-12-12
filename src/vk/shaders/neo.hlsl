// The Neo vehicle pipe's reflection, for Vulkan.
//
// This is src/extras/shaders/neoVehicle_VS.hlsl and neoVehicle_PS.hlsl: the
// engine's own lighting (the same LitColour the stock program uses), the view
// vector reflected about the world normal, and the environment map that
// NeoPipes::EnvMapRender draws for this frame - a picture of the street around
// the player, not a fixed sky texture.
//
// What the two shaders do that the stock one does not:
//   - the texture coordinate comes from the reflection vector, not from the
//     model. `N*dot(V,N)*2 - V` mirrored about the normal, its xy scaled into
//     0..1, is what puts the street on the paint.
//   - the reflection's strength is a Fresnel term: strong at grazing angles,
//     and scaled by the material's specular so a matte panel is not a mirror.
//   - Direct3D 9 draws the specular highlight as a second, additive pass; this
//     one program adds it, the way the material-effect program adds its
//     environment pass.
//
// The constants are the stock block at b0 (vk/shaders/stockblock.h) and this
// program's own at b1: the camera's world position and the three numbers the
// Direct3D 9 path keeps in the vehicle pipe (fresnel, specularity, power).

#include "stockblock.h"

cbuffer Neo : register(b1)
{
	float4 eyePos;		// the camera's world position
	float4 reflProps;	// x fresnel, y specularity, z power, w unused
};

struct VS_in
{
	float4 Position : POSITION;
	float3 Normal : NORMAL;
	float4 Prelight : COLOR0;
	float2 TexCoord : TEXCOORD0;
};

struct VS_out
{
	float4 Position : SV_Position;
	float3 TexCoord0 : TEXCOORD0;	// z is the fog factor
	float2 TexCoord1 : TEXCOORD1;
	float4 Color : COLOR0;
	float4 ReflColor : COLOR1;
};

VS_out VSNeo(VS_in input)
{
	VS_out output;

	output.Position = mul(combinedMat, input.Position);
	// Direct3D's clip space has +y up and Vulkan's has +y down.
	output.Position.y = -output.Position.y;

	float3 Vertex = mul(worldMat, input.Position).xyz;
	float3 Normal = normalize(mul(normalMat, float4(input.Normal, 0.0)).xyz);
	float3 viewVec = normalize(eyePos.xyz - Vertex);

	output.TexCoord0.xy = input.TexCoord;

	// PS2 clamps before the material colour, as the stock program does.
	output.Color = clamp(LitColour(input.Prelight, Vertex, Normal), 0.0, 1.0);
	output.Color *= matCol;

	// The reflected view vector, looked up in the environment map. The map was
	// rendered by a camera that is flipped in x and y, which is why the
	// coordinate is not mirrored here.
	float3 uv = Normal*dot(viewVec, Normal)*2.0 - viewVec;
	output.TexCoord1 = uv.xy*0.5 + 0.5;

	// Fresnel: a grazing surface reflects, a face-on one mostly does not. The
	// material's specular decides whether the panel reflects at all, which is
	// how the Direct3D 9 pipe reads it.
	float b = 1.0 - saturate(dot(viewVec, Normal));
	output.ReflColor = float4(0.0, 0.0, 0.0, 1.0);
	output.ReflColor.a = lerp(b*b*b*b*b, 1.0, reflProps.x)*surfSpecular;

	// The highlight: one directional light's specular lobe. Direct3D 9 sums
	// several; the first one is what a street at noon has over a car's roof.
	if(lightCounts.x > 0.0)
		output.ReflColor.rgb = DoDirLightSpec(lights[(int)firstLight.x], Normal,
		                                      viewVec, reflProps.z)*reflProps.y;

	output.TexCoord0.z = clamp((output.Position.w - fogEnd)*fogRange,
	                           fogDisable, 1.0);
	return output;
}

Texture2D tex0 : register(t0, space1);
Texture2D envTex : register(t1, space1);
SamplerState samp0 : register(s0, space2);

float4 PSNeo(VS_out input) : SV_Target
{
	float4 pass1 = input.Color;
	if(alphaParams.z > 0.5)
		pass1 *= tex0.Sample(samp0, input.TexCoord0.xy);

	float3 envmap = envTex.Sample(samp0, input.TexCoord1).rgb;
	pass1.rgb = lerp(pass1.rgb, envmap, saturate(input.ReflColor.a));

	// The body fogs like everything else; the highlight fades into black
	// because it is added on top.
	pass1.rgb = lerp(fogColour.rgb, pass1.rgb, input.TexCoord0.z);
	float3 accent = input.ReflColor.rgb*input.TexCoord0.z;

	// Direct3D 9 premultiplies the diffuse by its own alpha and adds the
	// highlight, with a source blend of one; the draw keeps that state.
	float4 color;
	color.rgb = pass1.rgb*pass1.a + accent;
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
