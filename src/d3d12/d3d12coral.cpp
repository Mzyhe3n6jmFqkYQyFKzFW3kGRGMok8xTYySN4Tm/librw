// The shaded object pass, the sun shadow map and the sky: Direct3D 12's half of
// Coral.
//
// The game's Coral side (extras/coral_d3d12.cpp) owns the model: which light
// this hour has, what a material's texture means, how a shadow lands. This file
// is the device half of it, and it is a port of the shader the Direct3D 9
// pipeline runs (extras/shaders/coralPbr_PS.hlsl) rather than a second look:
// the same cells of the same records, the same terms, the same tint, the same
// exposure and the same fog. Where the Direct3D 9 shader decodes a shadow depth
// from two colour bytes, this one reads a real depth target - the one thing the
// port is allowed to do differently, because Direct3D 12 has depth rasters the
// Direct3D 9 path could only fake.
//
// One shader pair serves the world and the objects. A world surface has no
// normal, and its triangle's own normal is derived from the screen-space
// derivatives of the world position; that is what lets the sun light a facade
// the game never normalled.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwd3d12.h"

#ifdef RW_D3D12

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>

#include "d3d12impl.h"

namespace rw {
namespace d3d12 {

// The shader's source. It is the Direct3D 9 source's model with the registers
// turned into constant buffers and the shadow depth decode replaced: every
// expression below is coralPbr_PS.hlsl's, so a change there is a change here.
static const char *coralSource = R"(
cbuffer Object : register(b0)
{
	float4x4 transform;	// world * view * proj
	float4x4 world;		// the atomic's own frame
};

cbuffer Frame : register(b1)
{
	float4 sunDir;
	float4 sunColor;
	float4 skyTop;
	float4 skyHorizon;
	float4 ground;
	float4 ambient;
	float4 ambientC0;
	float4 ambientC1;
	float4 eye;
	float4 misc;		// exposure, HDR target, daylight, debug view
	float4 occlusion;	// x: sky visibility strength (0 = off)
	float4 shadowRow0, shadowRow1, shadowRow2;
	float4 shadowDirection;
	float4 shadowTexel;
	float4 shadowDepth;
	float4 shadowBias;
	float4 nearRow0, nearRow1, nearRow2;
	float4 nearTexel;
	float4 nearDepth;
	float4 nearBias;
	float4 lights[64];
	float4 lightParams;
	float4 fogColor;
	float4 fogData;
};

cbuffer Material : register(b2)
{
	float4 coralMat;	// metalness, roughness, lightmap strength, gloss strength
	float4 coralFlags;
	float4 coralMatColour;
	float4 coralNormal;	// has a map, strength, tiling u, tiling v
	float4 coralNormalSize;	// width, height, world projection, unused
	float4 materialMaps;	// packed map, has ao, has roughness, has metalness
	float4 materialMisc;	// has emissive map, ao strength, unused, unused
	float4 emissionParams;	// emissive, strength, unused, unused
	float4 emissionColour;
};

Texture2D tex0 : register(t0);
Texture2D tex1 : register(t1);
Texture2D tex2 : register(t2);
Texture2D tex3 : register(t3);
Texture2D tex4 : register(t4);
Texture2D tex5 : register(t5);
Texture2D<float> shadowMap : register(t6);
SamplerState samp0 : register(s0);
SamplerState sampPoint : register(s1);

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
	float2 uv1 : TEXCOORD1;
	float3 worldPos : TEXCOORD2;
	float3 normal : TEXCOORD3;
	float3 fog : TEXCOORD4;
};

VSOut VSMain(VSIn i)
{
	VSOut o;
	float4 p = mul(transform, float4(i.pos, 1.0));
	o.pos = p;
	o.worldPos = mul(world, float4(i.pos, 1.0)).xyz;
	o.normal = mul((float3x3)world, i.normal);
	o.color = i.color;
	o.uv = i.uv;
	// The Direct3D 12 vertex layout carries one texture coordinate set; the
	// lightmap's second set is not in it, and the pipeline that uploads one is a
	// later phase.
	o.uv1 = float2(0.0, 0.0);
	// The fog is linear in view depth, as the Direct3D 9 shader computes it.
	float fog = clamp((p.w - fogData.y)*fogData.z, fogData.w, 1.0);
	o.fog = float3(fog, fog, fog);
	return o;
}

#define metalness	(coralMat.x)
#define roughness	(coralMat.y)
#define lightMapMul	(coralMat.z)
#define glossMul	(coralMat.w)

#define hasGloss	(coralFlags.x)
#define hasLightMap	(coralFlags.y)
#define surfAmbient	(coralFlags.z)

#define ldrExposure	(misc.x)
#define hdrTarget	(misc.y)
#define daylight	(misc.z)
#define debugView	(misc.w)

#define PI 3.14159265
#define CORAL_LIGHT_MAX 16
#define TINT_AMOUNT 0.35
#define OBJECT_LIFT 1.6

float3 ToLinear(float3 c)
{
	return pow(max(c, 0.0), 2.2);
}

float3 ToSrgb(float3 c)
{
	return pow(max(c, 0.0), 1.0/2.2);
}

float3 ToneCurve(float3 x)
{
	float3 c = saturate((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14));
	return c*(1.0/0.8035);
}

float3 SkyRadiance(float3 dir, float rough)
{
	float up = dir.y*0.5 + 0.5;
	float3 sky = lerp(skyHorizon.rgb, skyTop.rgb, up*up);
	float3 blur = lerp(skyHorizon.rgb, skyTop.rgb, 0.5);
	sky = lerp(sky, blur, sqrt(rough));
	return lerp(ground.rgb, sky, smoothstep(-0.25, 0.15, dir.y));
}

// The environment light at a normal: the two bands Coral built from the hour's
// own colours.
float3 AmbientLight(float3 n)
{
	return max(ambientC0.rgb + ambientC1.rgb*n.y, 0.0);
}

// CoralAO's sky visibility would go here; it is off in this phase, so the
// ambient is the bands and the material's own occlusion channel. The strength
// being zero is what makes the ground truth on both backends the same frame.
float SkyVisibility(float2 uv)
{
	return 1.0;
}

float2 EnvBRDF(float NoV, float rough)
{
	float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
	float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
	float4 r = rough*c0 + c1;
	float a004 = min(r.x*r.x, exp2(-9.28*NoV))*r.x + r.y;
	return float2(-1.04, 1.04)*a004 + r.zw;
}

float3 CoralLights(float3 N, float3 worldPos, float3 albedo)
{
	float count = lightParams.x;
	float gain = lightParams.y;
	float3 sum = float3(0.0, 0.0, 0.0);
	[loop] for(int i = 0; i < CORAL_LIGHT_MAX; i++){
		if(float(i) >= count)
			break;
		float4 posRange = lights[i*4 + 0];
		float4 colour = lights[i*4 + 1];
		float4 dirOuter = lights[i*4 + 2];
		float4 typeSlope = lights[i*4 + 3];
		float3 L;
		float atten;
		if(typeSlope.x > 1.5){
			L = -dirOuter.xyz;
			atten = 1.0;
		}else{
			float3 d = posRange.xyz - worldPos;
			float d2 = dot(d, d);
			float inv = rsqrt(max(d2, 1e-6));
			L = d*inv;
			float t = saturate(1.0 - d2*posRange.w);
			atten = t*t;
		}
		float cone = 1.0;
		if(typeSlope.x > 0.5 && typeSlope.x < 1.5)
			cone = saturate((dot(-L, dirOuter.xyz) - dirOuter.w)*typeSlope.y);
		float ndl = saturate(dot(N, L));
		sum += colour.rgb*(albedo*(ndl*atten*cone*gain*colour.w));
	}
	return sum;
}

float DistributionGGX(float NoH, float a)
{
	float a2 = a*a;
	float d = NoH*NoH*(a2 - 1.0) + 1.0;
	return a2/(PI*d*d);
}

float VisibilitySmith(float NoV, float NoL, float rough)
{
	float k = (rough + 1.0)*(rough + 1.0)/8.0;
	return (NoV/(NoV*(1.0 - k) + k))*(NoL/(NoL*(1.0 - k) + k));
}

// --- the sun shadow map -----------------------------------------------------

float3 CoralShadowCoordOf(float4 row0, float4 row1, float4 row2, float3 worldPos)
{
	float4 p = float4(worldPos, 1.0);
	return float3(dot(row0, p), dot(row1, p), dot(row2, p));
}

// This backend renders the map as a real depth target, so the depth is the
// texel's own value instead of two colour bytes.
float CoralShadowDepth(float2 uv)
{
	return shadowMap.SampleLevel(sampPoint, uv, 0);
}

// Five taps in a pentagon one and a half texels out, turned per pixel: the same
// ring the Direct3D 9 shader takes, over a map that needs no decode.
float CoralShadowRing(float2 uv, float2 texel, float depth)
{
	float ang = frac(sin(dot(uv, float2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
	float sa, ca;
	sincos(ang, sa, ca);
	float2 r0 = float2(ca, sa) * 1.5;
	float2 r1 = float2(ca * 0.30901699 - sa * 0.95105652,
	                   sa * 0.30901699 + ca * 0.95105652) * 1.5;
	float2 r2 = float2(ca * -0.80901699 - sa * 0.58778525,
	                   sa * -0.80901699 + ca * 0.58778525) * 1.5;
	float2 r3 = float2(ca * -0.80901699 - sa * -0.58778525,
	                   sa * -0.80901699 + ca * -0.58778525) * 1.5;
	float2 r4 = float2(ca * 0.30901699 - sa * -0.95105652,
	                   sa * 0.30901699 + ca * -0.95105652) * 1.5;
	float lit = 0.0;
	lit += depth > CoralShadowDepth(uv + r0 * texel) ? 0.0 : 1.0;
	lit += depth > CoralShadowDepth(uv + r1 * texel) ? 0.0 : 1.0;
	lit += depth > CoralShadowDepth(uv + r2 * texel) ? 0.0 : 1.0;
	lit += depth > CoralShadowDepth(uv + r3 * texel) ? 0.0 : 1.0;
	lit += depth > CoralShadowDepth(uv + r4 * texel) ? 0.0 : 1.0;
	return lit * 0.2;
}

float CoralShadowFactorFar(float3 worldPos, float3 normal)
{
	if(shadowTexel.w < 0.5)
		return 1.0;
	float texelWorld = shadowTexel.x * shadowDepth.z;
	float3 sc = CoralShadowCoordOf(shadowRow0, shadowRow1, shadowRow2,
	                               worldPos + normal * (texelWorld * 1.5));
	if(any(sc < 0.0) || any(sc > 1.0))
		return 1.0;
	float cosSun = saturate(dot(normal, -shadowDirection.xyz));
	// The receiver's own surface spans texel / N.L metres across one map
	// texel, so that is the depth its own compare needs. A wall nearly parallel
	// to the light needs tens of texels; a fixed cap is what striped it.
	float bias = (shadowBias.x + shadowBias.y / max(cosSun, 0.1)) / shadowDepth.y;
	return lerp(1.0, CoralShadowRing(sc.xy, shadowTexel.xy, sc.z - bias),
	            shadowDirection.w);
}

float CoralShadowFactor(float3 worldPos, float3 normal)
{
	return CoralShadowFactorFar(worldPos, normal);
}

float4 PSMain(VSOut input) : SV_Target
{
	float2 uv = input.uv;
	float4 t0 = tex0.Sample(samp0, uv);
	float3 base = t0.rgb;
	float alpha = input.color.a*coralMatColour.a*t0.a;

	float3 V = normalize(eye.xyz - input.worldPos);
	float3 N = input.normal;
	float nlen = length(N);
	float derived = 0.0;
	if(nlen > 1e-3)
		N = N/nlen;
	else{
		N = normalize(cross(ddx(input.worldPos), ddy(input.worldPos)));
		if(dot(N, V) < 0.0)
			N = -N;
		derived = 1.0;
	}

	// The material table's normal map, on the same solved tangent frame the
	// Direct3D 9 shader uses.
	float2 suv;
	if(coralNormalSize.z > 0.5){
		float3 an = abs(N);
		suv = an.y >= max(an.x, an.z) ? input.worldPos.xz
		    : (an.x >= an.z ? input.worldPos.zy : input.worldPos.xy);
	}else
		suv = uv;
	float2 nuv = suv * coralNormal.zw;
	float2 d1 = ddx(nuv);
	float2 d2 = ddy(nuv);
	float l1 = length(d1);
	float l2 = length(d2);
	float det = d1.x*d2.y - d1.y*d2.x;
	float normalOrtho = abs(det) / max(l1*l2, 1e-20);
	float footPrint = max(l1*coralNormalSize.x, l2*coralNormalSize.y);
	float usedNormal = 0.0;
	if(coralNormal.x > 0.5)
		usedNormal = smoothstep(0.10, 0.35, normalOrtho) *
		             (1.0 - smoothstep(3.0, 12.0, footPrint));
	if(usedNormal > 0.002){
		if(abs(det) < 1e-12)
			det = 1e-12;
		float3 dp1 = ddx(input.worldPos);
		float3 dp2 = ddy(input.worldPos);
		float3 pu = (dp1*d2.y - dp2*d1.y) / det;
		float3 pv = (dp2*d1.x - dp1*d2.x) / det;
		float4 texel = tex3.Sample(samp0, nuv);
		float3 n = texel.rgb*2.0 - 1.0;
		if(texel.a < 0.9995)
			n.x = texel.a*2.0 - 1.0;
		if(n.z < 0.0)
			n.z = sqrt(saturate(1.0 - dot(n.xy, n.xy)));
		n.xy *= coralNormal.y * usedNormal;
		float3 pert = n.x*pu / max(dot(pu, pu), 1e-12) +
		              n.y*pv / max(dot(pv, pv), 1e-12);
		N = normalize(N*n.z + pert - N*dot(N, pert));
	}
	float NoV = max(dot(N, V), 1e-4);

	// The standard set: R occlusion, G roughness, B metalness, A height, in one
	// sampler. A channel the table did not name keeps the scalar; a map minified
	// past a few texels per pixel fades back to it.
	float4 mapTexel = tex4.Sample(samp0, nuv);
	float mapFade = 1.0 - smoothstep(3.0, 12.0, footPrint);
	float roughPixel = lerp(roughness, mapTexel.g, materialMaps.z*mapFade);
	float metalPixel = lerp(metalness, mapTexel.b, materialMaps.w*mapFade);
	float aoPixel = lerp(1.0, mapTexel.r, materialMaps.y*materialMisc.y*mapFade);
	float3 emissiveTexel = lerp(float3(1.0, 1.0, 1.0),
	                            tex5.Sample(samp0, nuv).rgb, materialMisc.x);

	float skyVis = SkyVisibility(input.pos.xy);
	float occlusionAmount = min(skyVis, aoPixel);
	float3 env = AmbientLight(N)*occlusionAmount;

	float3 L = normalize(sunDir.xyz);
	float NoL = saturate(dot(N, L));
	float3 receiver = input.worldPos;
	if(derived < 0.5)
		receiver -= float3(0.0, 0.0, OBJECT_LIFT);
	float shadow = saturate(CoralShadowFactor(receiver, N));

	float3 color;
	float displaySpace = 0.0;
	float3 preOut = float3(0.0, 0.0, 0.0);

	if(derived > 0.5){
		// The world: the bake tints the albedo and is not a light.
		float3 tint = lerp(float3(1.0, 1.0, 1.0), saturate(input.color.rgb),
		                   TINT_AMOUNT);
		float3 albedo = ToLinear(base*coralMatColour.rgb*tint);
		if(hasLightMap > 0.5)
			albedo *= lerp(float3(1.0, 1.0, 1.0),
			               tex1.Sample(samp0, input.uv1).rgb, lightMapMul);
		float3 termAmb = albedo*env;
		float3 termSun = albedo*sunColor.rgb*(NoL*shadow);
		float3 termPts = CoralLights(N, input.worldPos, albedo);
		float mapSpec = saturate(materialMaps.z + materialMaps.w);
		float keepDiffuse = 1.0 - metalPixel*mapSpec;
		float3 spec = float3(0.0, 0.0, 0.0);
		if(mapSpec > 0.002){
			float rough = clamp(roughPixel, 0.03, 1.0);
			float a = rough*rough;
			float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalPixel);
			float3 H = normalize(V + L);
			float NoH = saturate(dot(N, H));
			float VoH = saturate(dot(V, H));
			float3 Fs = f0 + (1.0 - f0)*pow(1.0 - VoH, 5.0);
			float D = DistributionGGX(NoH, a);
			float vis = VisibilitySmith(NoV, max(NoL, 1e-4), rough);
			spec = D*vis*Fs*sunColor.rgb*NoL*shadow/(4.0*NoV);
			float3 R = reflect(-V, N);
			float2 ab = EnvBRDF(NoV, rough);
			spec += SkyRadiance(R, rough)*(f0*ab.x + ab.y)*occlusionAmount;
		}
		float3 lit = (termAmb + termSun + termPts)*keepDiffuse + spec*mapSpec;
		if(emissionParams.x > 0.5)
			lit += emissionColour.rgb*emissionParams.y*emissiveTexel;
		if(hasGloss > 0.5){
			float3 gloss = tex2.Sample(samp0, uv).rgb;
			float fres = 0.04 + 0.96*pow(1.0 - NoV, 5.0);
			lit += gloss*glossMul*fres*(env + sunColor.rgb*NoL);
		}
		if(debugView > 8.5 && debugView < 15.5){
			float3 term = debugView < 9.5 ? termAmb
			              : debugView < 10.5 ? termSun
			              : debugView < 11.5 ? termPts
			              : debugView < 12.5 ? lit
			              : debugView < 13.5 ? env
			              : debugView < 14.5 ? SkyVisibility(input.pos.xy).xxx
			              : occlusionAmount.xxx;
			return float4(min(term, float3(1.0, 1.0, 1.0)), 1.0);
		}
		if(hdrTarget > 0.5)
			color = lit*ldrExposure;
		else{
			color = ToSrgb(min(lit, float3(1.0, 1.0, 1.0)));
			displaySpace = 1.0;
		}
	}else{
		// A surface with real normals: the full metallic/roughness model.
		float3 albedo = ToLinear(base*coralMatColour.rgb);
		if(hasLightMap > 0.5)
			albedo *= lerp(float3(1.0, 1.0, 1.0),
			               tex1.Sample(samp0, input.uv1).rgb, lightMapMul);
		float rough = clamp(roughPixel, 0.03, 1.0);
		float a = rough*rough;
		float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalPixel);
		float3 H = normalize(V + L);
		float NoH = saturate(dot(N, H));
		float VoH = saturate(dot(V, H));
		float3 Fs = f0 + (1.0 - f0)*pow(1.0 - VoH, 5.0);
		float D = DistributionGGX(NoH, a);
		float vis = VisibilitySmith(NoV, max(NoL, 1e-4), rough);
		float3 kD = (1.0 - Fs)*(1.0 - metalPixel);
		float3 sun = sunColor.rgb;
		color = kD*albedo*(env + sun*NoL*shadow);
		color += D*vis*Fs*sun*NoL*shadow/(4.0*NoV);
		color += CoralLights(N, input.worldPos, albedo)*(kD*PI);
		float3 R = reflect(-V, N);
		float2 ab = EnvBRDF(NoV, rough);
		color += SkyRadiance(R, rough)*(f0*ab.x + ab.y);
		if(hasGloss > 0.5){
			float3 gloss = ToLinear(tex2.Sample(samp0, uv).rgb);
			float fres = 0.04 + 0.96*pow(1.0 - NoV, 5.0);
			color += gloss*glossMul*fres;
		}
		if(emissionParams.x > 0.5)
			color += emissionColour.rgb*emissionParams.y*emissiveTexel;
		color *= ldrExposure;
		if(hdrTarget < 0.5)
			color = ToSrgb(ToneCurve(color));
	}

	preOut = saturate(color);
	float3 fog = displaySpace > 0.5 ? fogColor.rgb : ToLinear(fogColor.rgb);
	color = lerp(fog, color, input.fog.x);

	if(debugView > 0.5){
		if(debugView < 1.5)
			color = base;		else if(debugView < 2.5)
			color = N*0.5 + 0.5;
		else if(debugView < 3.5)
			color = input.color.rgb;
		else if(debugView < 4.5)
			color = saturate(shadow).xxx;
		else if(debugView < 5.5)
			color = input.color.rgb;
		else if(debugView < 6.5)
			color = input.fog.xxx;
		else if(debugView < 7.5)
			color = float3(derived, metalPixel, roughPixel);
		else if(debugView < 8.5)
			color = preOut;
		else
			color = saturate(sunColor);
	}

	return float4(color, alpha);
}
)";

static const char *shadowSource = R"(
cbuffer Shadow : register(b0)
{
	float4x4 world;		// the atomic's own frame
	float4 shadowRow0;	// world -> u
	float4 shadowRow1;	// world -> v
	float4 shadowRow2;	// world -> depth
};

struct VSIn
{
	float3 pos : POSITION;
};

float4 VSMain(VSIn i) : SV_Position
{
	// The same three dot products the pixel shader samples with, so the map and
	// the receivers cannot disagree about where a point lands. Both texture axes
	// are flipped on the way in: the light's image plane as BuildLight lays it
	// out runs opposite to the raster's own origin, which is measured against
	// the Direct3D 9 map rather than assumed - an unflipped upload is a map
	// rotated 180 degrees, and that shadows the whole street.
	float4 p = mul(world, float4(i.pos, 1.0));
	float4 q = float4(p.xyz, 1.0);
	return float4(1.0 - 2.0*dot(shadowRow0, q),
	              2.0*dot(shadowRow1, q) - 1.0,
	              dot(shadowRow2, q), 1.0);
}
)";

// Coral's sky, ported from coralSky_PS.hlsl: the same gradient, sun, corona,
// clouds and stars, in the same linear space, so a sky pixel and a street pixel
// come out of one exposure.
static const char *skySource = R"(
cbuffer Sky : register(b0)
{
	float4 skySunDir;
	float4 skySunCore;
	float4 skySunCorona;
	float4 skyTop;
	float4 skyHorizon;
	float4 skyFog;
	float4 skyCamRight;
	float4 skyCamUp;
	float4 skyCamAt;
	float4 skyViewWindow;	// x, y: half extents; z: indoor
	float4 skyParams;	// daylight, cloud cover, seconds, HDR target
	float4 skyMisc;		// exposure, HDR target, unused, unused
};

#define daylight	(skyParams.x)
#define cloudCover	(skyParams.y)
#define skyTime		(skyParams.z)
#define indoor		(skyViewWindow.z)
#define ldrExposure	(skyMisc.x)
#define hdrTarget	(skyMisc.y)

float3 ToSrgb(float3 c)
{
	return pow(max(c, 0.0), 1.0/2.2);
}

float Hash(float2 p)
{
	return frac(sin(dot(p, float2(127.1, 311.7)))*43758.5453);
}

float Noise(float2 p)
{
	float2 i = floor(p);
	float2 f = frac(p);
	float2 u = f*f*(3.0 - 2.0*f);
	return lerp(lerp(Hash(i), Hash(i + float2(1.0, 0.0)), u.x),
	            lerp(Hash(i + float2(0.0, 1.0)),
	                 Hash(i + float2(1.0, 1.0)), u.x), u.y);
}

float Fbm(float2 p)
{
	float sum = 0.0;
	float amp = 0.5;
	[unroll] for(int i = 0; i < 5; i++){
		sum += amp*Noise(p);
		p = p*2.03 + float2(11.3, 7.1);
		amp *= 0.5;
	}
	return sum;
}

struct VSOut
{
	float4 pos : SV_Position;
	float2 ndc : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
	VSOut o;
	// One triangle over the screen: (-1,-1), (3,-1), (-1,3).
	float2 ndc = float2((id << 1) & 2, id & 2)*2.0 - 1.0;
	o.pos = float4(ndc, 0.0, 1.0);
	o.ndc = ndc;
	return o;
}

float4 PSMain(VSOut input) : SV_Target
{
	float3 dir = skyCamRight.xyz*(input.ndc.x*skyViewWindow.x) +
	             skyCamUp.xyz*(input.ndc.y*skyViewWindow.y) -
	             skyCamAt.xyz;
	dir = normalize(dir);

	if(indoor > 0.5)
		return float4(ToSrgb(skyFog.rgb), 1.0);

	float h = dir.z;
	float up = saturate(h);

	float3 haze = lerp(skyFog.rgb, float3(1.0, 0.98, 0.94),
	                   0.40*saturate(daylight));
	float3 horizon = lerp(skyHorizon.rgb, haze, 0.35);
	float3 zenith = skyTop.rgb*0.55;
	float3 sky = lerp(horizon, zenith, pow(up, 0.75));

	float3 flatDir = normalize(float3(dir.x, dir.y, 0.0001));
	float3 flatSun = normalize(float3(skySunDir.x, skySunDir.y, 0.0001));
	float towardsSun = saturate(dot(flatDir, flatSun)*0.5 + 0.5);
	float lowSun = saturate(skySunDir.z*6.0);
	sky += skySunCorona.rgb*pow(towardsSun, 6.0)*exp(-abs(h)*5.0)*0.30*lowSun;

	float cosSun = dot(dir, skySunDir.xyz);
	float visSun = saturate(skySunDir.z*25.0 + 0.9);
	float radius = max(0.04, skySunCore.w*0.013);
	float disc = smoothstep(cos(radius*1.25), cos(radius*0.8), cosSun)*visSun;
	float glow = pow(saturate(cosSun), 300.0)*0.55 +
	             pow(saturate(cosSun), 28.0)*0.07;
	sky += skySunCore.rgb*disc*2.5 + skySunCorona.rgb*glow*visSun;

	float2 cloudUV = dir.xy/(1.0 + max(h, 0.0))*2.2;
	cloudUV += float2(skyTime*0.006, skyTime*0.0025);
	float f = Fbm(cloudUV*1.3);
	float cover = saturate((f - (1.0 - cloudCover))*2.2);
	cover *= smoothstep(0.015, 0.16, h);
	float3 cloudLit = lerp(float3(0.02, 0.025, 0.035),
	                       lerp(skyFog.rgb, float3(1.0, 1.0, 1.0), 0.55)*1.15,
	                       saturate(daylight));
	cloudLit = lerp(cloudLit, skySunCorona.rgb*1.4,
	                lowSun*0.55*saturate(daylight*2.0));
	cloudLit *= 0.75 + 0.35*saturate(skySunDir.z);
	sky = lerp(sky, cloudLit, cover*0.9);

	float star = step(0.9975, Hash(floor(dir.xy*420.0 + dir.z*13.0)));
	sky += star*(1.0 - saturate(daylight*3.0))*0.7;

	float horizonFade = saturate(1.0 - abs(h)*16.0);
	sky = lerp(sky, skyFog.rgb, horizonFade*0.7);

	if(hdrTarget > 0.5)
		return float4(sky*ldrExposure, 1.0);
	return float4(ToSrgb(min(sky, float3(1.0, 1.0, 1.0))), 1.0);
}
)";

static bool32
compile(const char *source, const char *name, const char *entry,
        const char *target, ID3DBlob **blob)
{
	ID3DBlob *errors = nil;
	UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#ifdef _DEBUG
	flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif
	HRESULT hr = D3DCompile(source, strlen(source), name, nil, nil, entry,
	                        target, flags, 0, blob, &errors);
	if(FAILED(hr)){
		printf("d3d12: %s %s failed to compile: %s\n", name, entry,
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		if(errors)
			errors->Release();
		return 0;
	}
	if(errors)
		errors->Release();
	return 1;
}

// --- the shaded pipeline state ---------------------------------------------

static bool32
createCoralRoot(void)
{
	// b0: the transform (32 dwords); b1: the frame; b2: the material; t0..t5:
	// the six material textures as root descriptors; t6: the shadow map, a typed
	// view of a typeless depth resource, so it needs a descriptor slot.
	D3D12_ROOT_PARAMETER params[10];
	memset(params, 0, sizeof(params));

	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants.ShaderRegister = 0;
	params[0].Constants.Num32BitValues = 32;
	params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[1].Descriptor.ShaderRegister = 1;
	params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[2].Descriptor.ShaderRegister = 2;
	params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	for(int32 i = 0; i < 6; i++){
		// One single-descriptor table per texture. A root descriptor cannot be a
		// texture (it is a raw buffer view), and a table of one descriptor costs
		// one DWORD and lets the slot stay the texture's own: binding is
		// srvGpu(slot) and nothing is copied.
		static D3D12_DESCRIPTOR_RANGE ranges[6];
		memset(&ranges[i], 0, sizeof(ranges[i]));
		ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[i].NumDescriptors = 1;
		ranges[i].BaseShaderRegister = i;
		ranges[i].RegisterSpace = 0;
		ranges[i].OffsetInDescriptorsFromTableStart = 0;
		params[3+i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[3+i].DescriptorTable.NumDescriptorRanges = 1;
		params[3+i].DescriptorTable.pDescriptorRanges = &ranges[i];
		params[3+i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	}

	D3D12_DESCRIPTOR_RANGE range;
	memset(&range, 0, sizeof(range));
	range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	range.NumDescriptors = 1;
	range.BaseShaderRegister = 6;
	range.RegisterSpace = 0;
	range.OffsetInDescriptorsFromTableStart = 0;

	params[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[9].DescriptorTable.NumDescriptorRanges = 1;
	params[9].DescriptorTable.pDescriptorRanges = &range;
	params[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_STATIC_SAMPLER_DESC samplers[2];
	memset(samplers, 0, sizeof(samplers));
	samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	samplers[0].AddressU = samplers[0].AddressV = samplers[0].AddressW =
		D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	samplers[0].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	samplers[0].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
	samplers[0].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[0].ShaderRegister = 0;
	samplers[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	// The shadow map is point sampled: a filtered tap would average two depths
	// into a third that belongs to neither, which is why the PCF is taken in the
	// shader.
	samplers[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
	samplers[1].AddressU = samplers[1].AddressV = samplers[1].AddressW =
		D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	samplers[1].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	samplers[1].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
	samplers[1].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[1].ShaderRegister = 1;
	samplers[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_ROOT_SIGNATURE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.NumParameters = 10;
	desc.pParameters = params;
	desc.NumStaticSamplers = 2;
	desc.pStaticSamplers = samplers;
	desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

	ID3DBlob *sig = nil, *errors = nil;
	HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                         &sig, &errors);
	if(FAILED(hr)){
		printf("d3d12: coral root signature failed: %s\n",
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		if(errors)
			errors->Release();
		return 0;
	}
	hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
	                                  sig->GetBufferSize(),
	                                  IID_PPV_ARGS(&d12.coralRoot));
	sig->Release();
	return SUCCEEDED(hr);
}

static void
fillCoralState(D3D12_GRAPHICS_PIPELINE_STATE_DESC &pso, bool32 additive,
               bool32 depthWrite)
{
	pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
	if(additive){
		pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
	}else{
		pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
		pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
		pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlendAlpha =
			D3D12_BLEND_INV_SRC_ALPHA;
	}
	pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
	pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
	pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
		D3D12_COLOR_WRITE_ENABLE_ALL;

	pso.DepthStencilState.DepthEnable = TRUE;
	pso.DepthStencilState.DepthWriteMask = depthWrite
		? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
	pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	pso.DepthStencilState.StencilEnable = FALSE;

	pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	pso.RasterizerState.FrontCounterClockwise = FALSE;
	pso.RasterizerState.DepthClipEnable = TRUE;
	pso.RasterizerState.MultisampleEnable = FALSE;

	pso.SampleMask = UINT_MAX;
	pso.NumRenderTargets = 1;
	pso.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
	pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	pso.SampleDesc.Count = 1;
}

static bool32
createCoralPipeline(void)
{
	if(d12.coralReady)
		return 1;
	if(!createCoralRoot())
		return 0;

	ID3DBlob *vs = nil, *ps = nil;
	if(!compile(coralSource, "coral.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(coralSource, "coral.hlsl", "PSMain", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	D3D12_INPUT_ELEMENT_DESC layout[4] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, position),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, normal),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "COLOR", 0, DXGI_FORMAT_B8G8R8A8_UNORM, 0,
		  (UINT)offsetof(Im3DVertex, color),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, u),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
	};

	struct { bool32 additive; bool32 depthWrite; ID3D12PipelineState **out; }
	states[4] = {
		{ 0, 1, &d12.coralPSO },
		{ 1, 1, &d12.coralPSOAdd },
		{ 0, 0, &d12.coralPSOAlphaNoZ },
		{ 1, 0, &d12.coralPSOAddNoZ },
	};
	for(int i = 0; i < 4; i++){
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = d12.coralRoot;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.PS.pShaderBytecode = ps->GetBufferPointer();
		pso.PS.BytecodeLength = ps->GetBufferSize();
		pso.InputLayout.pInputElementDescs = layout;
		pso.InputLayout.NumElements = 4;
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		fillCoralState(pso, states[i].additive, states[i].depthWrite);
		HRESULT hr = d12.dev->CreateGraphicsPipelineState(
			&pso, IID_PPV_ARGS(states[i].out));
		if(FAILED(hr)){
			printf("d3d12: coral pipeline failed: 0x%08x\n", (unsigned)hr);
			vs->Release();
			ps->Release();
			return 0;
		}
	}
	vs->Release();
	ps->Release();
	d12.coralReady = 1;
	return 1;
}

// --- the shaded pass -------------------------------------------------------

static ObjFrameLighting pendingFrame;
static bool32 havePendingFrame;
static uint64 frameUploaded;
static D3D12_GPU_VIRTUAL_ADDRESS frameAddress;
static uint32 textureSlots[OBJTEX_COUNT];

void
objSetFrameLighting(const ObjFrameLighting *lighting)
{
	if(lighting == nil)
		return;
	pendingFrame = *lighting;
	havePendingFrame = 1;
}

// The frame's fog comes from the engine's own state, not from the game: it is
// the camera's range and the colour the frame set, exactly what the Direct3D 9
// uploader's c0 carries.
static void
fillFrameFog(ObjFrameLighting *frame)
{
	RGBA fog = stateCache.fogColor;
	frame->fogColor[0] = fog.red/255.0f;
	frame->fogColor[1] = fog.green/255.0f;
	frame->fogColor[2] = fog.blue/255.0f;
	frame->fogColor[3] = 1.0f;

	Camera *cam = (Camera*)engine->currentCamera;
	float32 start = 0.0f, end = 0.0f;
	if(cam){
		start = cam->fogPlane;
		end = cam->farPlane;
	}
	frame->fogData[0] = start;
	frame->fogData[1] = end;
	frame->fogData[2] = start != end ? 1.0f/(start - end) : 0.0f;
	frame->fogData[3] = stateCache.fogEnable ? 0.0f : 1.0f;
}

static bool32
ensureFrameRecord(void)
{
	if(frameUploaded == d12.frameSerial && frameAddress != 0)
		return 1;
	if(!havePendingFrame)
		return 0;
	ObjFrameLighting frame = pendingFrame;
	fillFrameFog(&frame);

	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(frame), &cpu, &gpu))
		return 0;
	memcpy(cpu, &frame, sizeof(frame));
	frameAddress = gpu;
	frameUploaded = d12.frameSerial;
	return 1;
}

void
objSetMaterial(const ObjMaterial *material)
{
	if(material == nil)
		return;
	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(*material), &cpu, &gpu))
		return;
	memcpy(cpu, material, sizeof(*material));
	d12.list->SetGraphicsRootConstantBufferView(2, gpu);
}

void
objSetTexture(int32 slot, Raster *raster)
{
	if(slot < 0 || slot >= OBJTEX_COUNT)
		return;
	uint32 srv = 0xFFFFFFFF;
	if(raster && raster->platform == PLATFORM_D3D12){
		RasterExt *ext = getRasterExt(raster);
		if(ext)
			srv = ext->srv;
	}
	if(srv == 0xFFFFFFFF)
		srv = whiteSrvSlot();
	textureSlots[slot] = srv;
}

bool32
objBeginAtomic(Atomic *atomic)
{
	if(!d12.real || atomic == nil || atomic->geometry == nil)
		return 0;
	if(atomic->geometry->flags & Geometry::NATIVE)
		return 0;
	if(!createCoralPipeline())
		return 0;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return 0;
	if(!ensureFrameRecord())
		return 0;

	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil)
		return 0;
	RawMatrix world, worldview, combined;
	convMatrix(&world, atomic->getFrame()->getLTM());
	RawMatrix::mult(&worldview, &world, &cam->devView);
	RawMatrix::mult(&combined, &worldview, &cam->devProj);

	bool32 additive = stateCache.srcBlend == BLENDONE &&
	                  stateCache.destBlend == BLENDONE;
	bool32 depthWrite = stateCache.zWrite != 0;
	ID3D12PipelineState *pso;
	if(additive)
		pso = depthWrite ? d12.coralPSOAdd : d12.coralPSOAddNoZ;
	else
		pso = depthWrite ? d12.coralPSO : d12.coralPSOAlphaNoZ;

	d12.list->SetGraphicsRootSignature(d12.coralRoot);
	d12.list->SetPipelineState(pso);

	float transform[32];
	memcpy(transform, &combined, 16*sizeof(float));
	memcpy(transform+16, &world, 16*sizeof(float));
	d12.list->SetGraphicsRoot32BitConstants(0, 32, transform, 0);
	d12.list->SetGraphicsRootConstantBufferView(1, frameAddress);
	uint32 shadow = shadowSrvSlot();
	if(shadow == 0xFFFFFFFF)
		shadow = whiteSrvSlot();
	d12.list->SetGraphicsRootDescriptorTable(9, srvGpu(shadow));
	return 1;
}

void
objDrawMesh(InstanceDataHeader *header, InstanceMesh *mesh)
{
	if(d12.list == nil || header == nil || mesh == nil)
		return;
	// The six material textures, each its own one-descriptor table.
	for(int32 i = 0; i < 6; i++){
		uint32 slot = textureSlots[i];
		if(slot == 0xFFFFFFFF)
			slot = whiteSrvSlot();
		d12.list->SetGraphicsRootDescriptorTable(3+i, srvGpu(slot));
	}

	D3D12_VERTEX_BUFFER_VIEW vb;
	vb.BufferLocation = header->vertexBuffer->GetGPUVirtualAddress();
	vb.SizeInBytes = header->totalNumVertex*header->stride;
	vb.StrideInBytes = header->stride;
	d12.list->IASetVertexBuffers(0, 1, &vb);

	D3D12_INDEX_BUFFER_VIEW ib;
	ib.BufferLocation = header->indexBuffer->GetGPUVirtualAddress();
	ib.SizeInBytes = header->totalNumIndex*2;
	ib.Format = DXGI_FORMAT_R16_UINT;
	d12.list->IASetIndexBuffer(&ib);

	d12.list->IASetPrimitiveTopology(header->strip
		? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
		: D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	// The index was rebased on the mesh's first vertex when the geometry was
	// converted; BaseVertex puts it back.
	d12.list->DrawIndexedInstanced(mesh->numIndices, 1, mesh->startIndex,
	                               (INT)mesh->minVert, 0);
	drawCalls++;
	if(header->strip){
		if(mesh->numIndices >= 3)
			drawnTriangles += mesh->numIndices-2;
	}else
		drawnTriangles += mesh->numIndices/3;
}

void
objEndAtomic(void)
{
	// Nothing to unbind: the next atomic binds its own records, and the frame's
	// own passes (Im2D, Im3D) bind their own pipeline state.
}

// --- the shadow map --------------------------------------------------------

// The map's typed view, allocated once: the resource itself is typeless, so the
// shader's Texture2D<float> needs a descriptor with R32_FLOAT on it, and a root
// descriptor carries no format.
static uint32 shadowSrv = 0xFFFFFFFF;
static float shadowRowsSrc[12];

uint32
shadowSrvSlot(void)
{
	return shadowSrv;
}

static bool32
createShadowMap(int32 resolution)
{
	if(resolution < 64)
		resolution = 64;
	if(resolution > SHADOW_MAX_RESOLUTION)
		resolution = SHADOW_MAX_RESOLUTION;

	if(d12.shadowMap && d12.shadowResolution == resolution)
		return 1;
	if(d12.shadowMap){
		d12.shadowMap->Release();
		d12.shadowMap = nil;
	}

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = resolution;
	desc.Height = resolution;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R32_TYPELESS;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = DXGI_FORMAT_D32_FLOAT;
	clear.DepthStencil.Depth = 1.0f;

	HRESULT hr = d12.dev->CreateCommittedResource(
		&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
		&clear, IID_PPV_ARGS(&d12.shadowMap));
	if(FAILED(hr)){
		printf("d3d12: shadow map creation failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	d12.shadowResolution = resolution;
	d12.shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;

	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	dsv.ptr += d12.dev->GetDescriptorHandleIncrementSize(
		D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	// The resource is typeless (it is read back through an R32_FLOAT view), so
	// the depth view must say what format it is: D3D12 has no default for a
	// typeless resource, and a view made without one is not a depth view.
	D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc;
	memset(&dsvDesc, 0, sizeof(dsvDesc));
	dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
	dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
	d12.dev->CreateDepthStencilView(d12.shadowMap, &dsvDesc, dsv);

	if(shadowSrv == 0xFFFFFFFF)
		shadowSrv = allocSrvSlot();
	D3D12_SHADER_RESOURCE_VIEW_DESC srv;
	memset(&srv, 0, sizeof(srv));
	srv.Format = DXGI_FORMAT_R32_FLOAT;
	srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srv.Texture2D.MostDetailedMip = 0;
	srv.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(d12.shadowMap, &srv, srvCpu(shadowSrv));

	if(d12.shadowPSO == nil){
		ID3DBlob *vs = nil;
		if(!compile(shadowSource, "coralShadow.hlsl", "VSMain", "vs_5_1", &vs))
			return 0;
		D3D12_ROOT_PARAMETER param;
		memset(&param, 0, sizeof(param));
		param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		param.Constants.ShaderRegister = 0;
		param.Constants.Num32BitValues = 32;
		param.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
		D3D12_ROOT_SIGNATURE_DESC sigdesc;
		memset(&sigdesc, 0, sizeof(sigdesc));
		sigdesc.NumParameters = 1;
		sigdesc.pParameters = &param;
		sigdesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
		ID3DBlob *sig = nil;
		if(FAILED(D3D12SerializeRootSignature(&sigdesc,
		                                      D3D_ROOT_SIGNATURE_VERSION_1,
		                                      &sig, nil))){
			vs->Release();
			return 0;
		}
		hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
		                                  sig->GetBufferSize(),
		                                  IID_PPV_ARGS(&d12.shadowRoot));
		sig->Release();
		if(FAILED(hr)){
			vs->Release();
			return 0;
		}

		D3D12_INPUT_ELEMENT_DESC layout[1] = {
			{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
			  (UINT)offsetof(Im3DVertex, position),
			  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		};
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = d12.shadowRoot;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.InputLayout.pInputElementDescs = layout;
		pso.InputLayout.NumElements = 1;
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pso.PS.pShaderBytecode = nil;
		pso.PS.BytecodeLength = 0;
		pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pso.RasterizerState.DepthClipEnable = TRUE;
		pso.DepthStencilState.DepthEnable = TRUE;
		pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
		pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
		pso.SampleMask = UINT_MAX;
		pso.NumRenderTargets = 0;
		pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		pso.SampleDesc.Count = 1;
		hr = d12.dev->CreateGraphicsPipelineState(&pso,
		                                          IID_PPV_ARGS(&d12.shadowPSO));
		vs->Release();
		if(FAILED(hr)){
			printf("d3d12: shadow pipeline failed: 0x%08x\n", (unsigned)hr);
			return 0;
		}
	}
	return 1;
}

void
shadowBegin(int32 resolution, const float rows[12])
{
	if(!d12.real || rows == nil)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;
	if(!createShadowMap(resolution))
		return;

	// The rows go to the shader as they are: its vertex stage reconstructs u, v
	// and the depth with the same dot products the pixel stage samples with. A
	// matrix built here would have to be their transpose in the engine's
	// row-vector convention, and getting that wrong is a half-depth map that
	// shadows everything.
	memcpy(shadowRowsSrc, rows, sizeof(shadowRowsSrc));

	if(d12.shadowState != (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.shadowMap;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore =
			(D3D12_RESOURCE_STATES)d12.shadowState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		d12.list->ResourceBarrier(1, &b);
		d12.shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
	}

	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	dsv.ptr += d12.dev->GetDescriptorHandleIncrementSize(
		D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	d12.list->OMSetRenderTargets(0, nil, FALSE, &dsv);

	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.shadowResolution;
	vp.Height = (float)d12.shadowResolution;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.shadowResolution;
	sc.bottom = d12.shadowResolution;
	d12.list->RSSetScissorRects(1, &sc);
	d12.list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0,
	                                nil);

	d12.list->SetGraphicsRootSignature(d12.shadowRoot);
	d12.list->SetPipelineState(d12.shadowPSO);
	d12.shadowReady = 1;
}

static void
shadowDrawGeometry(InstanceDataHeader *header, InstanceMesh *mesh)
{
	if(header == nil || mesh == nil)
		return;
	D3D12_VERTEX_BUFFER_VIEW vb;
	vb.BufferLocation = header->vertexBuffer->GetGPUVirtualAddress();
	vb.SizeInBytes = header->totalNumVertex*header->stride;
	vb.StrideInBytes = header->stride;
	d12.list->IASetVertexBuffers(0, 1, &vb);

	D3D12_INDEX_BUFFER_VIEW ib;
	ib.BufferLocation = header->indexBuffer->GetGPUVirtualAddress();
	ib.SizeInBytes = header->totalNumIndex*2;
	ib.Format = DXGI_FORMAT_R16_UINT;
	d12.list->IASetIndexBuffer(&ib);

	d12.list->IASetPrimitiveTopology(header->strip
		? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
		: D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	// The index was rebased on the mesh's first vertex when the geometry was
	// converted; BaseVertex puts it back.
	d12.list->DrawIndexedInstanced(mesh->numIndices, 1, mesh->startIndex,
	                               (INT)mesh->minVert, 0);
	drawCalls++;
}

void
shadowDrawAtomic(Atomic *atomic)
{
	if(!d12.real || !d12.swapchainValid || atomic == nil ||
	   atomic->geometry == nil || d12.shadowReady == 0)
		return;
	Geometry *geo = atomic->geometry;
	if(geo->flags & Geometry::NATIVE)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header == nil){
		// The scene has not drawn this geometry yet, so it has no vertex
		// buffer. Instancing it here is the same conversion the first draw
		// would have made.
		ObjPipeline *pipe = (ObjPipeline*)atomic->getPipeline();
		if(pipe == nil || pipe->instanceCB == nil)
			return;
		header = rwNewT(InstanceDataHeader, 1,
		                memHint(MEMDUR_EVENT, ID_GEOMETRY));
		header->platform = PLATFORM_D3D12;
		geo->instData = header;
		pipe->instanceCB(geo, header, 0);
	}
	if(header == nil || header->vertexBuffer == nil || header->indexBuffer == nil)
		return;

	RawMatrix world;
	convMatrix(&world, atomic->getFrame()->getLTM());
	float constants[32];
	memcpy(constants, &world, 16*sizeof(float));
	memcpy(constants+16, shadowRowsSrc, 12*sizeof(float));
	d12.list->SetGraphicsRoot32BitConstants(0, 32, constants, 0);

	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++)
		shadowDrawGeometry(header, inst);
}

void
shadowEnd(void)
{
	if(!d12.real || d12.shadowReady == 0)
		return;
	if(d12.shadowState == (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.shadowMap;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		d12.list->ResourceBarrier(1, &b);
		d12.shadowState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	}

	// Hand the frame's own targets back: the pass runs inside the scene
	// camera's command list, and the draw after it is the world.
	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	d12.list->OMSetRenderTargets(1, &d12.currentRTV, FALSE, &dsv);
	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.width;
	vp.Height = (float)d12.height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.width;
	sc.bottom = d12.height;
	d12.list->RSSetScissorRects(1, &sc);
}

// --- the sky ---------------------------------------------------------------

static bool32
createSkyPipeline(void)
{
	if(d12.skyPSO)
		return 1;
	ID3DBlob *vs = nil, *ps = nil;
	if(!compile(skySource, "coralSky.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(skySource, "coralSky.hlsl", "PSMain", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	D3D12_ROOT_PARAMETER param;
	memset(&param, 0, sizeof(param));
	param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	param.Descriptor.ShaderRegister = 0;
	param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	D3D12_ROOT_SIGNATURE_DESC sigdesc;
	memset(&sigdesc, 0, sizeof(sigdesc));
	sigdesc.NumParameters = 1;
	sigdesc.pParameters = &param;
	sigdesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
	ID3DBlob *sig = nil;
	if(FAILED(D3D12SerializeRootSignature(&sigdesc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                      &sig, nil))){
		vs->Release();
		ps->Release();
		return 0;
	}
	HRESULT hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
	                                          sig->GetBufferSize(),
	                                          IID_PPV_ARGS(&d12.skyRoot));
	sig->Release();
	if(FAILED(hr)){
		vs->Release();
		ps->Release();
		return 0;
	}

	D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
	memset(&pso, 0, sizeof(pso));
	pso.pRootSignature = d12.skyRoot;
	pso.VS.pShaderBytecode = vs->GetBufferPointer();
	pso.VS.BytecodeLength = vs->GetBufferSize();
	pso.PS.pShaderBytecode = ps->GetBufferPointer();
	pso.PS.BytecodeLength = ps->GetBufferSize();
	pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	pso.RasterizerState.DepthClipEnable = FALSE;
	// The sky is behind everything: no depth test, no depth write, no blend.
	pso.DepthStencilState.DepthEnable = FALSE;
	pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	pso.BlendState.RenderTarget[0].BlendEnable = FALSE;
	pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
		D3D12_COLOR_WRITE_ENABLE_ALL;
	pso.SampleMask = UINT_MAX;
	pso.NumRenderTargets = 1;
	pso.RTVFormats[0] = DXGI_FORMAT_B8G8R8A8_UNORM;
	pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	pso.SampleDesc.Count = 1;
	hr = d12.dev->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&d12.skyPSO));
	vs->Release();
	ps->Release();
	if(FAILED(hr)){
		printf("d3d12: sky pipeline failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	return 1;
}

void
skyDraw(const SkyRecord *sky)
{
	if(!d12.real || sky == nil)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;
	if(!createSkyPipeline())
		return;

	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(*sky), &cpu, &gpu))
		return;
	memcpy(cpu, sky, sizeof(*sky));

	d12.list->SetGraphicsRootSignature(d12.skyRoot);
	d12.list->SetPipelineState(d12.skyPSO);
	d12.list->SetGraphicsRootConstantBufferView(0, gpu);
	d12.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	d12.list->DrawInstanced(3, 1, 0, 0);
	drawCalls++;
	drawnTriangles++;
}

// --- open/close ------------------------------------------------------------

// Reads the shadow map back once, at device close, and reports what is in it:
// the range of stored depths and how many texels hold a caster. An empty map
// and a map full of casters read the same in a screenshot; this is the number
// that tells them apart.
static void
shadowDump(void)
{
	if(!d12.real || d12.shadowMap == nil || d12.shadowResolution <= 0 ||
	   d12.queue == nil || d12.dev == nil)
		return;
	flushGpu();

	int32 res = d12.shadowResolution;
	uint64 bytes = (uint64)res*res*4;

	ID3D12Resource *readback = nil;
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = bytes;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
	                                           &desc,
	                                           D3D12_RESOURCE_STATE_COPY_DEST,
	                                           nil, IID_PPV_ARGS(&readback))))
		return;

	ID3D12CommandAllocator *alloc = nil;
	ID3D12GraphicsCommandList *list = nil;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                          IID_PPV_ARGS(&alloc))) ||
	   FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                     alloc, nil, IID_PPV_ARGS(&list)))){
		if(alloc)
			alloc->Release();
		readback->Release();
		return;
	}

	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = d12.shadowMap;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore =
		(D3D12_RESOURCE_STATES)d12.shadowState;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);

	D3D12_TEXTURE_COPY_LOCATION dst;
	memset(&dst, 0, sizeof(dst));
	dst.pResource = readback;
	dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
	dst.PlacedFootprint.Footprint.Width = res;
	dst.PlacedFootprint.Footprint.Height = res;
	dst.PlacedFootprint.Footprint.Depth = 1;
	dst.PlacedFootprint.Footprint.RowPitch = res*4;
	D3D12_TEXTURE_COPY_LOCATION src;
	memset(&src, 0, sizeof(src));
	src.pResource = d12.shadowMap;
	src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	src.SubresourceIndex = 0;
	list->CopyTextureRegion(&dst, 0, 0, 0, &src, nil);

	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = (D3D12_RESOURCE_STATES)d12.shadowState;
	list->ResourceBarrier(1, &b);
	list->Close();
	ID3D12CommandList *lists[1] = { list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	if(d12.fence->GetCompletedValue() < d12.fenceCounter){
		d12.fence->SetEventOnCompletion(d12.fenceCounter, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, 8000);
	}

	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		float lo = 2.0f, hi = -1.0f;
		uint32 casters = 0, nan = 0;
		float *pixels = nil;
		if(SUCCEEDED(readback->Map(0, nil, (void**)&pixels))){
			uint32 buckets[10];
			memset(buckets, 0, sizeof(buckets));
			for(int32 i = 0; i < res*res; i++){
				float d = pixels[i];
				if(!(d == d)){
					nan++;
					continue;
				}
				if(d < lo) lo = d;
				if(d > hi) hi = d;
				if(d < 0.9999f) casters++;
				int32 b = (int32)(d*10.0f);
				if(b < 0) b = 0;
				if(b > 9) b = 9;
				buckets[b]++;
			}
			float centre = pixels[(res/2)*res + res/2];
			fprintf(f, "shadow map: %dx%d, depth %.4f..%.4f, casters %.1f%%, "
			        "centre %.4f, deciles %u %u %u %u %u %u %u %u %u %u, nan %u\n",
			        res, res, lo, hi, 100.0f*casters/(float)(res*res), centre,
			        buckets[0], buckets[1], buckets[2], buckets[3], buckets[4],
			        buckets[5], buckets[6], buckets[7], buckets[8], buckets[9],
			        nan);
			readback->Unmap(0, nil);
		}
		fclose(f);
	}

	list->Release();
	alloc->Release();
	readback->Release();
}

void
coralOpen(void)
{
	shadowSrv = 0xFFFFFFFF;
	frameUploaded = 0;
	frameAddress = 0;
	havePendingFrame = 0;
	for(int32 i = 0; i < OBJTEX_COUNT; i++)
		textureSlots[i] = 0;
}

void
coralClose(void)
{
	shadowDump();
	if(d12.coralPSO){ d12.coralPSO->Release(); d12.coralPSO = nil; }
	if(d12.coralPSOAdd){ d12.coralPSOAdd->Release(); d12.coralPSOAdd = nil; }
	if(d12.coralPSOAlphaNoZ){
		d12.coralPSOAlphaNoZ->Release();
		d12.coralPSOAlphaNoZ = nil;
	}
	if(d12.coralPSOAddNoZ){
		d12.coralPSOAddNoZ->Release();
		d12.coralPSOAddNoZ = nil;
	}
	if(d12.coralRoot){ d12.coralRoot->Release(); d12.coralRoot = nil; }
	if(d12.shadowPSO){ d12.shadowPSO->Release(); d12.shadowPSO = nil; }
	if(d12.shadowRoot){ d12.shadowRoot->Release(); d12.shadowRoot = nil; }
	if(d12.shadowMap){ d12.shadowMap->Release(); d12.shadowMap = nil; }
	if(shadowSrv != 0xFFFFFFFF){
		freeSrvSlot(shadowSrv);
		shadowSrv = 0xFFFFFFFF;
	}
	if(d12.skyPSO){ d12.skyPSO->Release(); d12.skyPSO = nil; }
	if(d12.skyRoot){ d12.skyRoot->Release(); d12.skyRoot = nil; }
	d12.coralReady = 0;
	d12.shadowReady = 0;
}

}
}

#endif	// RW_D3D12
