// The engine's lighting, as every object program here sees it.
//
// This is src/d3d/shaders/standardConstants.h's register file turned into one
// cbuffer at b0 - HLSL for SPIR-V has no loose constants - and the arithmetic
// of src/d3d/shaders/lighting.h, which is included rather than copied so a
// directional, a point or a spot cannot answer differently in two programs.
//
// The struct below is the contract the CPU side fills: vkobj.cpp's
// StockConstants is the same layout, field for field, and it is compared by
// size (704 bytes) rather than trusted.

#include "../../d3d/shaders/lighting.h"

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

// The lit colour of a vertex: its prelight plus the hour's ambient and up to
// eight directionals, points and spots, each already packed by enumerateLights.
// Not clamped and not multiplied by the material colour - the callers differ
// exactly there, and that difference is what the environment map uses.
float4 LitColour(float4 prelight, float3 V, float3 N)
{
	float4 c = prelight;
	c.rgb += ambientLight.rgb*surfAmbient;

	int i;
	int numDir = (int)lightCounts.x;
	int numPoint = (int)lightCounts.y;
	int numSpot = (int)lightCounts.z;
	int firstDir = (int)firstLight.x;
	int firstPoint = (int)firstLight.y;
	int firstSpot = (int)firstLight.z;

	for(i = 0; i < numDir; i++)
		c.xyz += DoDirLight(lights[i + firstDir], N)*surfDiffuse;
	for(i = 0; i < numPoint; i++)
		c.xyz += DoPointLight(lights[i + firstPoint], V, N)*surfDiffuse;
	for(i = 0; i < numSpot; i++)
		c.xyz += DoSpotLight(lights[i + firstSpot], V, N)*surfDiffuse;
	return c;
}
