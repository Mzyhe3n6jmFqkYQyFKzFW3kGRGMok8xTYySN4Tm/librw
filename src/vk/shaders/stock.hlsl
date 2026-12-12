// The engine's own object shader: the stock pipeline, Coral off.
//
// This is src/d3d/shaders/default_VS.hlsl and default_PS.hlsl, and it is the
// picture D3D9 ships when Coral is off. The lighting model is librw's own -
// ambient plus up to eight directionals, points and spots, each already packed
// by `enumerateLights` - and the arithmetic is `lighting.h`'s, term for term,
// so a surface here answers the same question a D3D9 surface does.
//
// What Vulkan changes:
//   - the loose registers c0..c49 become one cbuffer at b0, because HLSL for
//     SPIR-V has no loose constants; the CPU side fills that block field for
//     field in this order;
//   - the texture is set 1 binding 0 and the sampler set 2 binding 0;
//   - clip-space y is negated once, and the alpha test lives in the pixel
//     shader (Vulkan has no fixed-function alpha test) with the same
//     three-value encoding the other new backends use.

struct Light
{
	float4 color;		// rgb and radius
	float4 position;	// xyz and -cos(cone angle)
	float4 direction;	// xyz and falloff clamp
};

cbuffer Stock : register(b0)
{
	float4x4 combinedMat;	// world * view * proj
	float4x4 worldMat;	// the atomic's own frame
	float4x4 normalMat;	// the same, as the normal matrix
	float4 matCol;
	float4 surfProps;	// x ambient, y specular, z diffuse
	float4 fogData;		// start, end, range, disable
	float4 ambientLight;
	float4 lightCounts;	// x directionals, y points, z spots
	float4 firstLight;	// x directionals, y points, z spots (indices)
	Light lights[8];
	float4 fogColour;
	float4 alphaParams;	// func, ref, has texture, 0
};

#define surfAmbient (surfProps.x)
#define surfSpecular (surfProps.y)
#define surfDiffuse (surfProps.z)

#define fogStart (fogData.x)
#define fogEnd (fogData.y)
#define fogRange (fogData.z)
#define fogDisable (fogData.w)

struct VS_in
{
	float4 Position : POSITION;
	float3 Normal : NORMAL;
	// The declaration order *is* the attribute location in SPIR-V, and the
	// pipeline binds location 2 to the packed colour and 3 to the texture
	// coordinate. The Direct3D 9 struct declares them the other way round;
	// keeping the semantic names and swapping the order is what makes the two
	// layouts the same layout.
	float4 Prelight : COLOR0;
	float2 TexCoord : TEXCOORD0;
};

struct VS_out
{
	float4 Position : SV_Position;
	float3 TexCoord0 : TEXCOORD0;	// z is the fog factor
	float4 Color : COLOR0;
};

float3 DoDirLight(Light L, float3 N)
{
	float l = max(0.0, dot(N, -L.direction.xyz));
	return l*L.color.xyz;
}

float3 DoPointLight(Light L, float3 V, float3 N)
{
	// As on PS2
	float3 dir = V - L.position.xyz;
	float dist = length(dir);
	float atten = max(0.0, (1.0 - dist/L.color.w));
	float l = max(0.0, dot(N, -normalize(dir)));
	return l*L.color.xyz*atten;
}

float3 DoSpotLight(Light L, float3 V, float3 N)
{
	// As on PS2
	float3 dir = V - L.position.xyz;
	float dist = length(dir);
	float atten = max(0.0, (1.0 - dist/L.color.w));
	dir /= dist;
	float l = max(0.0, dot(N, -dir));
	float pcos = dot(dir, L.direction.xyz);	// cos to point
	float ccos = -L.position.w;		// cos of cone
	float falloff = (pcos - ccos)/(1.0 - ccos);
	if(falloff < 0)	// outside of cone
		l = 0;
	l *= max(falloff, L.direction.w);	// falloff clamp
	return l*L.color.xyz*atten;
}

VS_out VSMain(VS_in input)
{
	VS_out output;

	output.Position = mul(combinedMat, input.Position);
	// Direct3D's clip space has +y up and Vulkan's has +y down.
	output.Position.y = -output.Position.y;

	float3 Vertex = mul(worldMat, input.Position).xyz;
	float3 Normal = mul(normalMat, float4(input.Normal, 0.0)).xyz;

	output.TexCoord0.xy = input.TexCoord;

	output.Color = input.Prelight;
	output.Color.rgb += ambientLight.rgb*surfAmbient;

	int i;
	int numDir = (int)lightCounts.x;
	int numPoint = (int)lightCounts.y;
	int numSpot = (int)lightCounts.z;
	int firstDir = (int)firstLight.x;
	int firstPoint = (int)firstLight.y;
	int firstSpot = (int)firstLight.z;

	for(i = 0; i < numDir; i++)
		output.Color.xyz += DoDirLight(lights[i + firstDir], Normal)*surfDiffuse;
	for(i = 0; i < numPoint; i++)
		output.Color.xyz += DoPointLight(lights[i + firstPoint], Vertex, Normal)*surfDiffuse;
	for(i = 0; i < numSpot; i++)
		output.Color.xyz += DoSpotLight(lights[i + firstSpot], Vertex, Normal)*surfDiffuse;

	// PS2 clamps before the material colour
	output.Color = clamp(output.Color, 0.0, 1.0);
	output.Color *= matCol;

	output.TexCoord0.z = clamp((output.Position.w - fogEnd)*fogRange, fogDisable, 1.0);
	return output;
}

Texture2D tex0 : register(t0, space1);
SamplerState samp0 : register(s0, space2);

float4 PSMain(VS_out input) : SV_Target
{
	float4 color = input.Color;
	if(alphaParams.z > 0.5)
		color *= tex0.Sample(samp0, input.TexCoord0.xy);
	color.rgb = lerp(fogColour.rgb, color.rgb, input.TexCoord0.z);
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
